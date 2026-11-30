//! Hardware H.264 / H.265 decode backend via Apple VideoToolbox
//! (`VTDecompressionSession`).
//!
//! The inverse of the encode VideoToolbox backend. We receive Annex-B access
//! units (parameter sets inline ahead of each keyframe: SPS/PPS for H.264,
//! VPS/SPS/PPS for H.265), so we:
//! - pull the parameter sets out of the stream and build a
//!   `CMVideoFormatDescription`, (re)creating the decompression session whenever
//!   they change. A track whose description carries them builds the session at
//!   open, so a stream VideoToolbox has no decoder for is refused before
//!   subscribing rather than at its first keyframe;
//! - repackage the slice NALs as AVCC/HVCC (4-byte length-prefixed) in a
//!   `CMSampleBuffer`, the form VideoToolbox decodes;
//! - request NV12 output and hand the `CVPixelBuffer` back as-is, so a decoded
//!   frame stays GPU-resident. It is downloaded to I420 only when a consumer
//!   asks, via the same path the capture surfaces use.
//!
//! Hand-written on the raw `objc2-video-toolbox` bindings; there's no
//! higher-level crate we trust. Decoding is synchronous (no async flag). Each
//! sample carries its access unit's presentation time, and for a sequence
//! whose SPS allows reordering it goes in with temporal processing on, so
//! VideoToolbox delays pictures until they come out in presentation order, as
//! every other backend's do. A delayed picture comes out after a later decode,
//! or at the flush, which waits for every delayed frame. A sequence whose SPS
//! rules reordering out goes in without it, so each picture comes back from
//! the decode call that fed it.

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::sync::{Mutex, MutexGuard, PoisonError};

use bytes::Bytes;
use moq_mux::codec::annexb::NalIterator;
use moq_net::{TimeOverflow, Timestamp};
use objc2_core_foundation::{CFDictionary, CFNumber, CFNumberType, CFRetained, CFString};
use objc2_core_media::{
	CMBlockBuffer, CMFormatDescription, CMSampleBuffer, CMSampleTimingInfo, CMTime,
	CMVideoFormatDescriptionCreateFromH264ParameterSets, CMVideoFormatDescriptionCreateFromHEVCParameterSets,
	kCMBlockBufferAssureMemoryNowFlag, kCMTimeInvalid,
};
use objc2_core_video::{
	CVImageBuffer, CVPixelBuffer, CVPixelBufferGetHeight, CVPixelBufferGetWidth, kCVPixelBufferPixelFormatTypeKey,
	kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
};
use objc2_video_toolbox::{
	VTDecodeFrameFlags, VTDecodeInfoFlags, VTDecompressionOutputCallbackRecord, VTDecompressionSession,
	kVTCouldNotFindVideoDecoderErr, kVTVideoDecoderUnsupportedDataFormatErr,
};

use super::{Backend, Codec, Config, Stream, reorder};
use crate::frame::{Surface, apple::PixelBuffer};
use crate::{Error, Frame};

pub(crate) const NAME: &str = "videotoolbox";

/// A parameter-set NAL we pull out of the stream to (re)build the format
/// description; `Slice` is everything else (the coded picture data we decode).
enum NalKind {
	Vps,
	Sps,
	Pps,
	Slice,
}

/// One access unit taken apart: the parameter sets it carries and its slices
/// in the 4-byte length-prefixed form VideoToolbox decodes.
#[derive(Default)]
struct Split {
	vps: Option<Bytes>,
	sps: Option<Bytes>,
	pps: Option<Bytes>,
	avcc: Vec<u8>,
}

impl Split {
	/// `NalIterator` yields the parameter-set NALs as zero-copy `Bytes`
	/// (sub-slices of `access_unit`), so they need no copy.
	fn new(codec: Codec, access_unit: Bytes) -> Result<Self, Error> {
		let mut split = Self {
			avcc: Vec::with_capacity(access_unit.len()),
			..Self::default()
		};
		let mut handle = |nal: Bytes| match nal_kind(&nal, codec) {
			NalKind::Vps => split.vps = Some(nal),
			NalKind::Sps => split.sps = Some(nal),
			NalKind::Pps => split.pps = Some(nal),
			NalKind::Slice => {
				split.avcc.extend_from_slice(&(nal.len() as u32).to_be_bytes());
				split.avcc.extend_from_slice(&nal);
			}
		};

		// `NalIterator` yields every NAL except the last (it has no trailing start
		// code); `flush` returns that final one.
		let mut buf = access_unit;
		let mut nals = NalIterator::new(&mut buf);
		for nal in nals.by_ref() {
			handle(nal.map_err(moq_mux::Error::from)?);
		}
		if let Some(nal) = nals.flush().map_err(moq_mux::Error::from)? {
			handle(nal);
		}
		Ok(split)
	}
}

/// What the output callback made of one sample.
enum Output {
	/// The decoded picture.
	Picture(PixelBuffer),
	/// VideoToolbox dropped the frame without an error.
	Dropped,
	/// The decode failed with this status.
	Failed(i32),
}

/// Where the C output callback drops what it made of each sample, with the id
/// of the sample. Boxed so its address is a stable refcon for the session.
///
/// Behind a mutex because Apple documents only that a delayed frame's callback
/// may come after `VTDecompressionSessionDecodeFrame` returns, not that it comes
/// during a later call into the session or on which thread. So `receive`
/// drains it too, as well as every decode and the flush.
#[derive(Default)]
struct Sink {
	outputs: Vec<(u64, Output)>,
}

/// Locks the sink, ignoring poison: the callback never panics while holding it,
/// and must not panic into VideoToolbox.
fn lock(sink: &Mutex<Sink>) -> MutexGuard<'_, Sink> {
	sink.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A live decompression session and what it was built from.
struct Session {
	session: CFRetained<VTDecompressionSession>,
	/// The format description the session and its samples use.
	format: CFRetained<CMFormatDescription>,
	/// The exact ordered parameter sets it was built from, so a mid-stream
	/// change triggers a rebuild.
	built_from: Vec<Bytes>,
	/// The flags every sample of the session goes in with.
	flags: VTDecodeFrameFlags,
}

impl Session {
	/// Finish the pictures the session delayed into the sink, then invalidate
	/// it, returning the status of the wait.
	///
	/// `VTDecompressionSessionWaitForAsynchronousFrames` calls
	/// `VTDecompressionSessionFinishDelayedFrames` itself, so this also emits
	/// the frames temporal processing delayed.
	fn finish(self) -> i32 {
		unsafe { self.session.wait_for_asynchronous_frames() }
	}
}

impl Drop for Session {
	/// Wait out every callback, then invalidate, so none can outlive the sink
	/// its refcon points at: a release alone leaves VideoToolbox free to call
	/// back later.
	fn drop(&mut self) {
		unsafe {
			self.session.wait_for_asynchronous_frames();
			self.session.invalidate();
		}
	}
}

pub(crate) struct VideoToolbox {
	/// Which codec's parameter sets and format description to build (H.264 needs
	/// SPS+PPS; H.265 also needs VPS).
	codec: Codec,
	/// Built lazily once the parameter sets first arrive, rebuilt if they change.
	session: Option<Session>,
	/// Latest parameter sets seen, persisted across access units (a delta frame
	/// carries none).
	vps: Option<Bytes>,
	sps: Option<Bytes>,
	pps: Option<Bytes>,
	/// The id of the next input sample, passed as its source frame refcon.
	sample_index: u64,
	/// The timestamp of every sample VideoToolbox has not called back for yet,
	/// by the id the callback returns. An entry leaves when its callback is
	/// collected, or when its session is replaced or flushed, never to make
	/// room: a picture VideoToolbox holds for reordering keeps its timestamp
	/// however long it is held.
	pending: HashMap<u64, Timestamp>,
	sink: Box<Mutex<Sink>>,
	/// Pictures paired with their timestamps, waiting for `receive`.
	ready: VecDeque<Frame>,
}

impl Drop for VideoToolbox {
	/// Tear the session down before the sink it calls back into is freed,
	/// rather than leaning on field order.
	fn drop(&mut self) {
		self.session.take();
	}
}

impl VideoToolbox {
	/// Open a decoder for `stream` (H.264 or H.265). The session is built from
	/// the description's parameter sets when the track has them, otherwise once
	/// the first keyframe's arrive.
	/// `config` is accepted for signature parity; VideoToolbox decodes at the
	/// stream's native size (callers scale the frames themselves).
	pub(crate) fn open(stream: &Stream, _config: &Config) -> Result<Box<dyn Backend>, Error> {
		Ok(Box::new(Self::new(stream)?))
	}

	fn new(stream: &Stream) -> Result<Self, Error> {
		let codec = stream.codec;
		if !matches!(codec, Codec::H264 | Codec::H265) {
			return Err(Error::codec(anyhow::anyhow!(
				"VideoToolbox {} decode is not wired",
				codec.label()
			)));
		}
		let mut backend = Self {
			codec,
			session: None,
			vps: None,
			sps: None,
			pps: None,
			sample_index: 0,
			pending: HashMap::new(),
			sink: Box::default(),
			ready: VecDeque::new(),
		};
		if let Some(parameter_sets) = &stream.parameter_sets {
			let split = Split::new(codec, parameter_sets.clone())?;
			backend.ensure_session(split.vps, split.sps, split.pps)?;
		}
		tracing::info!(decoder = NAME, codec = ?codec, "opened video decoder");
		Ok(backend)
	}

	/// The ordered parameter sets the format description needs, or `None` if any
	/// required one hasn't been seen yet. H.264: `[SPS, PPS]`; H.265: `[VPS, SPS,
	/// PPS]`.
	fn param_sets(&self) -> Option<Vec<Bytes>> {
		let sps = self.sps.clone()?;
		let pps = self.pps.clone()?;
		match self.codec {
			Codec::H264 => Some(vec![sps, pps]),
			Codec::H265 => Some(vec![self.vps.clone()?, sps, pps]),
			Codec::Av1 | Codec::Vp8 | Codec::Vp9 => None,
		}
	}

	/// (Re)build the decompression session when the parameter sets first appear
	/// or change, leaving none while the set is still incomplete.
	///
	/// A session being replaced is finished and collected first, so the
	/// pictures it delayed queue ahead of the new session's rather than being
	/// lost with it, and its failures are logged rather than reported.
	fn ensure_session(&mut self, vps: Option<Bytes>, sps: Option<Bytes>, pps: Option<Bytes>) -> Result<(), Error> {
		if let Some(vps) = vps {
			self.vps = Some(vps);
		}
		if let Some(sps) = sps {
			self.sps = Some(sps);
		}
		if let Some(pps) = pps {
			self.pps = Some(pps);
		}
		let Some(params) = self.param_sets() else {
			return Ok(());
		};

		// Reuse the existing session if it was built from these exact sets.
		if self
			.session
			.as_ref()
			.is_some_and(|session| session.built_from == params)
		{
			return Ok(());
		}
		if let Some(old) = self.session.take() {
			// A failure of the old session is not the new access unit's, so it
			// is logged rather than refusing what may be a good keyframe.
			let status = old.finish();
			if status != 0 {
				tracing::warn!(
					decoder = NAME,
					status,
					"the replaced decompression session failed to finish"
				);
			}
			// Every callback of the old session is in the sink now. Collecting
			// them logs their failures, and whatever sample is still pending
			// never gets a callback, so its timestamp goes too.
			self.collect(0..0);
			self.pending.clear();
		}

		let format = create_format_description(self.codec, &params)?;
		let attrs = nv12_output_attributes()?;

		let refcon = (&*self.sink as *const Mutex<Sink>).cast_mut().cast::<c_void>();
		let record = VTDecompressionOutputCallbackRecord {
			decompressionOutputCallback: Some(output_callback),
			decompressionOutputRefCon: refcon,
		};

		let mut session_ptr: *mut VTDecompressionSession = ptr::null_mut();
		let status = unsafe {
			VTDecompressionSession::create(
				None,
				&format,
				None,
				Some(&attrs),
				&record,
				NonNull::new(&mut session_ptr).unwrap(),
			)
		};
		let session = NonNull::new(session_ptr)
			.filter(|_| status == 0)
			.map(|p| unsafe { CFRetained::from_raw(p) })
			.ok_or_else(|| {
				// VideoToolbox has no decoder, hardware or software, for this format.
				if status == kVTCouldNotFindVideoDecoderErr || status == kVTVideoDecoderUnsupportedDataFormatErr {
					Error::UnsupportedCodec(format!(
						"VideoToolbox has no decoder for this {} stream ({status})",
						self.codec.label()
					))
				} else {
					Error::codec(anyhow::anyhow!("VTDecompressionSessionCreate failed: {status}"))
				}
			})?;

		let flags = decode_flags(self.codec, self.sps.as_deref());
		tracing::debug!(decoder = NAME, ?flags, "built the decompression session");
		self.session = Some(Session {
			session,
			format,
			built_from: params,
			flags,
		});
		Ok(())
	}

	/// Submit one access unit to the session, giving each sample the next id.
	fn submit(&mut self, access_unit: Bytes, timestamp: Timestamp) -> Result<(), Error> {
		// Video is timed: pictures are reordered by time, which an unscaled one lacks.
		let time = presentation_time(timestamp)?;

		// Split the Annex-B access unit, pull out any parameter sets, and gather
		// the slices into length-prefixed (4-byte) form.
		let Split { vps, sps, pps, avcc } = Split::new(self.codec, access_unit)?;

		// A rebuild finishes the old session and queues its delayed pictures.
		self.ensure_session(vps, sps, pps)?;
		// No parameter sets yet (e.g. a delta frame before the first keyframe).
		let Some(live) = &self.session else {
			return Ok(());
		};
		// A parameter-set-only access unit has nothing to decode.
		if avcc.is_empty() {
			return Ok(());
		}

		let buffer = make_sample_buffer(&avcc, &live.format, time)?;
		let sample = self.sample_index;
		self.sample_index += 1;
		// Kept until the sample's callback is collected, however long
		// VideoToolbox holds its picture.
		self.pending.insert(sample, timestamp);
		// The sample's id rides through as its source frame refcon, which the
		// callback gets back with the picture whenever VideoToolbox emits it.
		let refcon = ptr::without_provenance_mut::<c_void>(sample as usize);
		let status = unsafe { live.session.decode_frame(&buffer, live.flags, refcon, ptr::null_mut()) };
		if status != 0 {
			// Apple does not say whether a refused sample still gets a callback,
			// so its timestamp goes now rather than waiting for one.
			self.pending.remove(&sample);
			return Err(Error::codec(anyhow::anyhow!(
				"VTDecompressionSessionDecodeFrame failed: {status}"
			)));
		}
		Ok(())
	}

	/// Collect every callback output in the sink, returning the status of a
	/// failure among the samples in `own`.
	fn collect(&mut self, own: Range<u64>) -> Option<i32> {
		let mut sink = lock(&self.sink);
		collect(sink.outputs.drain(..), &mut self.pending, &mut self.ready, own)
	}
}

/// Pair each callback output with its sample's timestamp, queueing the
/// pictures, and return the status of a failure among the samples in `own`.
///
/// A delayed callback can fail an earlier sample, or report a sample from a
/// session already drained. That failure is logged rather than reported, so a
/// keyframe that decoded fine is not taken for a refused one. A picture whose
/// timestamp is unknown is dropped on its own, and the rest still queue.
fn collect(
	outputs: impl Iterator<Item = (u64, Output)>,
	pending: &mut HashMap<u64, Timestamp>,
	ready: &mut VecDeque<Frame>,
	own: Range<u64>,
) -> Option<i32> {
	let mut failure = None;
	for (sample, output) in outputs {
		let timestamp = pending.remove(&sample);
		match output {
			Output::Picture(surface) => match timestamp {
				Some(timestamp) => ready.push_back(Frame::new(timestamp, Surface::PixelBuffer(surface))),
				None => tracing::warn!(decoder = NAME, sample, "dropped a picture of an unknown sample"),
			},
			Output::Dropped => tracing::debug!(decoder = NAME, sample, "VideoToolbox dropped a frame"),
			Output::Failed(status) if own.contains(&sample) => failure = Some(status),
			Output::Failed(status) => {
				tracing::warn!(decoder = NAME, sample, status, "an earlier sample failed to decode")
			}
		}
	}
	failure
}

impl Backend for VideoToolbox {
	fn decode(&mut self, access_unit: Bytes, timestamp: Timestamp, _keyframe: bool) -> Result<(), Error> {
		let first = self.sample_index;
		let submitted = self.submit(access_unit, timestamp);
		// Collected whatever `submit` returned, so no callback result outlives
		// this call to fail a later access unit. Only a failure of the sample
		// this call submitted fails it.
		let failure = self.collect(first..self.sample_index);
		submitted?;
		match failure {
			Some(status) => Err(Error::codec(anyhow::anyhow!(
				"VideoToolbox decode callback failed: decode status {status}"
			))),
			None => Ok(()),
		}
	}

	fn receive(&mut self) -> Result<Option<Frame>, Error> {
		// A delayed picture can arrive between calls, on a thread of
		// VideoToolbox's; any failure it brings belongs to an earlier sample.
		self.collect(0..0);
		Ok(self.ready.pop_front())
	}

	fn flush(&mut self) -> Result<(), Error> {
		// Waiting also finishes the frames temporal processing delayed.
		let status = self.session.take().map_or(0, Session::finish);
		// Every failure the drain collects is the flush's.
		let failure = self.collect(0..u64::MAX);
		// Nothing calls back for these any more.
		self.pending.clear();

		if status != 0 {
			return Err(Error::codec(anyhow::anyhow!(
				"VTDecompressionSessionWaitForAsynchronousFrames failed: {status}"
			)));
		}
		match failure {
			Some(status) => Err(Error::codec(anyhow::anyhow!(
				"VideoToolbox drain callback failed: decode status {status}"
			))),
			None => Ok(()),
		}
	}

	fn name(&self) -> &str {
		NAME
	}
}

/// The flags the samples of a sequence go in with: temporal processing, which
/// lets VideoToolbox delay a picture until it is next in presentation order,
/// unless the sequence's SPS rules reordering out. With it set VideoToolbox may
/// hold pictures even then, which would add a frame interval of latency to
/// every stream without B-frames. An SPS that cannot be read keeps it, since
/// pictures in the wrong order are worse than late ones.
fn decode_flags(codec: Codec, sps: Option<&[u8]>) -> VTDecodeFrameFlags {
	match sps.and_then(|sps| reorder::reorders(codec, sps)) {
		Some(false) => VTDecodeFrameFlags::empty(),
		Some(true) | None => VTDecodeFrameFlags::Frame_EnableTemporalProcessing,
	}
}

/// The presentation time VideoToolbox orders delayed pictures by: the access
/// unit's timestamp at its own scale, or in nanoseconds when that scale does
/// not fit a `CMTime`'s `i32`. An unscaled timestamp has no time to order by,
/// so it is refused, as are times past `i64`.
fn presentation_time(timestamp: Timestamp) -> Result<CMTime, TimeOverflow> {
	let scale = timestamp.scale().ok_or(TimeOverflow)?;
	let (value, scale) = match i32::try_from(scale.as_u64()) {
		Ok(scale) => (u128::from(timestamp.value()), scale),
		Err(_) => (timestamp.as_nanos()?, 1_000_000_000),
	};
	let value = i64::try_from(value).map_err(|_| TimeOverflow)?;
	Ok(unsafe { CMTime::new(value, scale) })
}

/// C callback VideoToolbox invokes from decode or drain for each decoded frame.
/// Retains the NV12 pixel buffer so the picture stays on the GPU.
unsafe extern "C-unwind" fn output_callback(
	refcon: *mut c_void,
	source_frame_refcon: *mut c_void,
	status: i32,
	_flags: VTDecodeInfoFlags,
	image_buffer: *mut CVImageBuffer,
	_pts: CMTime,
	_duration: CMTime,
) {
	let mut sink = lock(unsafe { &*(refcon as *const Mutex<Sink>) });
	// The sample id `decode` passed in as this frame's refcon.
	let sample = source_frame_refcon.addr() as u64;
	if status != 0 {
		sink.outputs.push((sample, Output::Failed(status)));
		return;
	}
	let Some(image) = NonNull::new(image_buffer) else {
		sink.outputs.push((sample, Output::Dropped));
		return;
	};

	// The decoded image buffer is a CVPixelBuffer; retain it (the callback only
	// borrows) and keep it as-is rather than downloading here. The retain is also
	// what stops VideoToolbox handing this buffer back out of its pool while a
	// consumer still holds the frame. The flip side: a consumer that hoards frames
	// holds pool buffers, so the pool (not CPU memory) is the pressure point now.
	let pixel_buffer = unsafe { CFRetained::retain(image.cast::<CVPixelBuffer>()) };
	let width = CVPixelBufferGetWidth(&pixel_buffer) as u32;
	let height = CVPixelBufferGetHeight(&pixel_buffer) as u32;

	sink.outputs
		.push((sample, Output::Picture(PixelBuffer::new(pixel_buffer, width, height))));
}

/// Build a `CMVideoFormatDescription` from the ordered parameter-set NAL units
/// (`[SPS, PPS]` for H.264; `[VPS, SPS, PPS]` for H.265).
fn create_format_description(codec: Codec, params: &[Bytes]) -> Result<CFRetained<CMFormatDescription>, Error> {
	let pointers: Vec<NonNull<u8>> = params
		.iter()
		.map(|p| {
			NonNull::new(p.as_ptr() as *mut u8).ok_or_else(|| Error::codec(anyhow::anyhow!("empty parameter set")))
		})
		.collect::<Result<_, _>>()?;
	let sizes: Vec<usize> = params.iter().map(|p| p.len()).collect();
	let count = params.len();
	// `pointers` / `sizes` must outlive the call below; keep them named so they're
	// not dropped while the C function reads through these raw pointers.
	let pointers_ptr = NonNull::new(pointers.as_ptr() as *mut NonNull<u8>).unwrap();
	let sizes_ptr = NonNull::new(sizes.as_ptr() as *mut usize).unwrap();

	let mut format_ptr: *const CMFormatDescription = ptr::null();
	// 4-byte NAL length prefixes (AVCC/HVCC), matching make_sample_buffer.
	let status = match codec {
		Codec::H264 => unsafe {
			CMVideoFormatDescriptionCreateFromH264ParameterSets(
				None,
				count,
				pointers_ptr,
				sizes_ptr,
				4,
				NonNull::new(&mut format_ptr).unwrap(),
			)
		},
		Codec::H265 => unsafe {
			CMVideoFormatDescriptionCreateFromHEVCParameterSets(
				None,
				count,
				pointers_ptr,
				sizes_ptr,
				4,
				None, // no extensions
				NonNull::new(&mut format_ptr).unwrap(),
			)
		},
		Codec::Av1 | Codec::Vp8 | Codec::Vp9 => {
			return Err(Error::codec(anyhow::anyhow!(
				"VideoToolbox {} decode is not wired",
				codec.label()
			)));
		}
	};
	NonNull::new(format_ptr as *mut CMFormatDescription)
		.filter(|_| status == 0)
		.map(|p| unsafe { CFRetained::from_raw(p) })
		.ok_or_else(|| {
			Error::codec(anyhow::anyhow!(
				"CMVideoFormatDescriptionCreateFrom*ParameterSets failed: {status}"
			))
		})
}

/// Wrap an AVCC (length-prefixed) access unit in a `CMSampleBuffer` for decode.
/// The block buffer owns a fresh copy of the bytes, so the sample outlives `avcc`.
fn make_sample_buffer(
	avcc: &[u8],
	format: &CMFormatDescription,
	presentation_time: CMTime,
) -> Result<CFRetained<CMSampleBuffer>, Error> {
	let mut block_ptr: *mut CMBlockBuffer = ptr::null_mut();
	let status = unsafe {
		CMBlockBuffer::create_with_memory_block(
			None,
			ptr::null_mut(),
			avcc.len(),
			None,
			ptr::null(),
			0,
			avcc.len(),
			kCMBlockBufferAssureMemoryNowFlag,
			NonNull::new(&mut block_ptr).unwrap(),
		)
	};
	let block = NonNull::new(block_ptr)
		.filter(|_| status == 0)
		.map(|p| unsafe { CFRetained::from_raw(p) })
		.ok_or_else(|| Error::codec(anyhow::anyhow!("CMBlockBufferCreateWithMemoryBlock failed: {status}")))?;

	let status = unsafe {
		CMBlockBuffer::replace_data_bytes(
			NonNull::new(avcc.as_ptr() as *mut c_void).unwrap(),
			&block,
			0,
			avcc.len(),
		)
	};
	if status != 0 {
		return Err(Error::codec(anyhow::anyhow!(
			"CMBlockBufferReplaceDataBytes failed: {status}"
		)));
	}

	let sizes: [usize; 1] = [avcc.len()];
	let timing = CMSampleTimingInfo {
		duration: unsafe { kCMTimeInvalid },
		presentationTimeStamp: presentation_time,
		decodeTimeStamp: unsafe { kCMTimeInvalid },
	};
	let mut sample_ptr: *mut CMSampleBuffer = ptr::null_mut();
	let status = unsafe {
		CMSampleBuffer::create_ready(
			None,
			Some(&block),
			Some(format),
			1,
			1,
			&timing,
			1,
			sizes.as_ptr(),
			NonNull::new(&mut sample_ptr).unwrap(),
		)
	};
	NonNull::new(sample_ptr)
		.filter(|_| status == 0)
		.map(|p| unsafe { CFRetained::from_raw(p) })
		.ok_or_else(|| Error::codec(anyhow::anyhow!("CMSampleBufferCreateReady failed: {status}")))
}

/// Build the destination attributes requesting NV12 output, so the download path
/// (which expects NV12) always gets it regardless of the decoder's native format.
fn nv12_output_attributes() -> Result<CFRetained<CFDictionary>, Error> {
	let format = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange as i32;
	let number = unsafe { CFNumber::new(None, CFNumberType::SInt32Type, &format as *const i32 as *const c_void) }
		.ok_or_else(|| Error::codec(anyhow::anyhow!("failed to build CFNumber")))?;

	let key = (unsafe { kCVPixelBufferPixelFormatTypeKey } as *const CFString).cast::<c_void>();
	let value = (number.as_ref() as *const CFNumber).cast::<c_void>();
	let mut keys: [*const c_void; 1] = [key];
	let mut values: [*const c_void; 1] = [value];
	unsafe {
		CFDictionary::new(
			None,
			keys.as_mut_ptr(),
			values.as_mut_ptr(),
			1,
			&objc2_core_foundation::kCFTypeDictionaryKeyCallBacks,
			&objc2_core_foundation::kCFTypeDictionaryValueCallBacks,
		)
	}
	.ok_or_else(|| Error::codec(anyhow::anyhow!("failed to build NV12 attributes dictionary")))
}

/// Classify a NAL by its header so the parameter sets can be split out. H.264
/// carries the type in the low 5 bits of one header byte (SPS 7, PPS 8); H.265
/// uses bits 1..=6 of a two-byte header (VPS 32, SPS 33, PPS 34).
fn nal_kind(nal: &[u8], codec: Codec) -> NalKind {
	let Some(&b) = nal.first() else {
		return NalKind::Slice;
	};
	match codec {
		Codec::H264 => match b & 0x1f {
			7 => NalKind::Sps,
			8 => NalKind::Pps,
			_ => NalKind::Slice,
		},
		Codec::H265 => match (b >> 1) & 0x3f {
			32 => NalKind::Vps,
			33 => NalKind::Sps,
			34 => NalKind::Pps,
			_ => NalKind::Slice,
		},
		Codec::Av1 | Codec::Vp8 | Codec::Vp9 => NalKind::Slice,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// A track whose description carries its parameter sets gets its session at
	/// open, which is where VideoToolbox answers whether it has a decoder for the
	/// stream, and its first keyframe reuses that session.
	#[test]
	fn a_description_builds_the_session_at_open() {
		// x264's High profile SPS and PPS for a 64x64 picture.
		const SPS: &[u8] = &[
			0x67, 0x64, 0x00, 0x0a, 0xac, 0xd9, 0x44, 0x26, 0xc0, 0x44, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03,
			0x00, 0x08, 0x3c, 0x48, 0x96, 0x58,
		];
		const PPS: &[u8] = &[0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0];
		let parameter_sets = moq_mux::codec::annexb::build_prefix(&[Bytes::from_static(SPS), Bytes::from_static(PPS)]);
		let stream = Stream {
			parameter_sets: Some(parameter_sets.clone()),
			..Codec::H264.into()
		};

		let mut backend = VideoToolbox::new(&stream).unwrap();
		let opened: *const VTDecompressionSession = &*backend.session.as_ref().expect("no session at open").session;

		let split = Split::new(Codec::H264, parameter_sets).unwrap();
		backend.ensure_session(split.vps, split.sps, split.pps).unwrap();
		let session: *const VTDecompressionSession = &*backend.session.as_ref().expect("no session").session;
		assert!(
			ptr::eq(opened, session),
			"the keyframe's parameter sets rebuilt the session"
		);
	}

	/// Pictures of a stream with B-frames come out in presentation order, each
	/// with its own access unit's timestamp, including those VideoToolbox still
	/// delays when the stream ends.
	#[test]
	fn b_frames_come_out_in_presentation_order() {
		let mut backend = VideoToolbox::new(&Codec::H264.into()).unwrap();
		crate::decode::conformance::check_presentation_order(NAME, &mut backend);
	}

	/// A stream whose SPS rules reordering out goes in without temporal
	/// processing, so each picture comes back from the decode call that fed it
	/// rather than one frame interval later: libx264's Main with picture order
	/// count type 2, moq-vaapi's Main with a VUI `max_num_reorder_frames` of 0,
	/// and libx264's Constrained Baseline. A stream with B-frames keeps it.
	#[test]
	fn a_stream_without_reordering_is_not_held_back() {
		for (name, stream) in [
			(
				"libx264 Main",
				&include_bytes!("../test_data/main_64x64_yellow_5f.h264")[..],
			),
			(
				"moq-vaapi Main",
				&include_bytes!("../test_data/main_poc0_64x64_pattern_5f.h264")[..],
			),
			(
				"libx264 Baseline",
				&include_bytes!("../test_data/seq_64x64_pattern_5f.h264")[..],
			),
		] {
			let mut backend = VideoToolbox::new(&Codec::H264.into()).unwrap();
			for (index, unit) in crate::decode::conformance::split(stream).into_iter().enumerate() {
				let decoded = backend
					.decode_all(unit.payload, unit.timestamp, unit.keyframe)
					.expect("decode");
				let flags = backend.session.as_ref().expect("a session").flags;
				assert!(flags.is_empty(), "{name}: temporal processing is on");
				let timestamps: Vec<_> = decoded.iter().map(|frame| frame.timestamp).collect();
				assert_eq!(
					timestamps,
					[unit.timestamp],
					"{name}: access unit {index} was held back"
				);
			}
			assert!(backend.flush_all().expect("flush").is_empty(), "{name}");
		}

		let mut backend = VideoToolbox::new(&Codec::H264.into()).unwrap();
		let units = crate::decode::conformance::split(include_bytes!("../test_data/bframes_64x64_pattern_30f.h264"));
		let first = units.into_iter().next().expect("a keyframe");
		backend.decode(first.payload, first.timestamp, first.keyframe).unwrap();
		let flags = backend.session.as_ref().expect("a session").flags;
		assert_eq!(flags, VTDecodeFrameFlags::Frame_EnableTemporalProcessing);
	}

	/// An unscaled timestamp has no time for VideoToolbox to order by.
	#[test]
	fn an_unscaled_timestamp_is_refused() {
		let mut backend = VideoToolbox::new(&Codec::H264.into()).unwrap();
		let units = crate::decode::conformance::split(include_bytes!("../test_data/seq_64x64_pattern_5f.h264"));
		let first = units.into_iter().next().expect("a keyframe");
		let refused = backend.decode(first.payload, Timestamp::unscaled(0), true);
		assert!(matches!(refused, Err(Error::TimeOverflow(_))), "{refused:?}");
	}

	/// A delayed failure of an earlier sample, or one from a session already
	/// drained, does not fail the current access unit, while its own failure
	/// does. Every failure leaves the sink either way, so none is left to fail
	/// a later access unit.
	#[test]
	fn only_the_current_sample_fails_its_decode() {
		let mut pending: HashMap<_, _> = (0..3)
			.map(|sample| (sample, Timestamp::from_micros(sample).unwrap()))
			.collect();
		let mut ready = VecDeque::new();

		let outputs = vec![(0, Output::Failed(-12909))];
		assert_eq!(collect(outputs.into_iter(), &mut pending, &mut ready, 2..3), None);
		assert!(!pending.contains_key(&0), "a failed sample keeps its timestamp");

		let outputs = vec![(1, Output::Failed(-12909)), (2, Output::Failed(-12911))];
		assert_eq!(
			collect(outputs.into_iter(), &mut pending, &mut ready, 2..3),
			Some(-12911)
		);
		assert!(pending.is_empty());
		assert!(ready.is_empty());
	}

	/// A picture keeps its own sample's timestamp however many samples went in
	/// since, and one whose timestamp is unknown is dropped without the pictures
	/// collected with it.
	#[test]
	fn pictures_keep_their_timestamps() {
		let size = crate::Size::new(16, 16);
		let picture = || {
			let i420 = crate::I420::new(size, vec![0x80; crate::I420::len(size).unwrap()]).unwrap();
			Output::Picture(crate::frame::apple::nv12_surface(&i420))
		};
		let at = |sample: u64| Timestamp::from_micros(sample * 1000).unwrap();
		let mut pending: HashMap<_, _> = (0..100).map(|sample| (sample, at(sample))).collect();
		let mut ready = VecDeque::new();

		// Sample 0 was held while 99 later ones went in; sample 1000 was never fed.
		let outputs = vec![(0, picture()), (1000, picture()), (99, picture()), (5, Output::Dropped)];
		assert_eq!(collect(outputs.into_iter(), &mut pending, &mut ready, 0..0), None);
		let timestamps: Vec<_> = ready.iter().map(|frame| frame.timestamp).collect();
		assert_eq!(timestamps, [at(0), at(99)]);
		assert_eq!(pending.len(), 97, "a collected sample kept its timestamp");
	}

	/// A timestamp goes in at its own scale when that fits a `CMTime`, and in
	/// nanoseconds when it does not.
	#[test]
	fn presentation_times() {
		let time = presentation_time(Timestamp::from_scale(3003, 90_000).unwrap()).unwrap();
		assert_eq!((time.value, time.timescale), (3003, 90_000));
		let fine = 1u64 << 40;
		let time = presentation_time(Timestamp::from_scale(fine, fine).unwrap()).unwrap();
		assert_eq!((time.value, time.timescale), (1_000_000_000, 1_000_000_000));
		assert!(presentation_time(Timestamp::unscaled(7)).is_err());
	}
}
