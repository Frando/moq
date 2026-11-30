//! Whether a sequence's pictures can come out of decoding order, read off its
//! SPS.
//!
//! A decoder that reorders holds a picture until it knows no later one in
//! decoding order is shown before it. For a stream that never reorders, which
//! covers what most cameras and hardware encoders send, that wait is a frame
//! interval of latency for nothing, so a backend whose decoder cannot tell on
//! its own asks here.

use h264_reader::nal::sps::{PicOrderCntType, SeqParameterSet};
use h264_reader::nal::{Nal, RefNal, UnitType};

use super::Codec;

/// `profile_idc` of H.264 Baseline, which Constrained Baseline shares.
const BASELINE: u8 = 66;

/// Parses an H.264 SPS NAL unit, or `None` when it is malformed.
pub(super) fn parse_h264_sps(nal: &[u8]) -> Option<SeqParameterSet> {
	// RefNal panics on an empty NAL unit.
	if nal.is_empty() {
		return None;
	}
	let parsed = RefNal::new(nal, &[], true);
	if parsed.header().ok()?.nal_unit_type() != UnitType::SeqParameterSet {
		return None;
	}
	SeqParameterSet::from_bits(parsed.rbsp_bits()).ok()
}

/// Returns whether an H.264 SPS says outright that output order is decoding
/// order: picture order count type 2 (8.2.1.3), or a VUI
/// `max_num_reorder_frames` of 0 (E.2.1).
pub(super) fn h264_rules_out_reordering(sps: &SeqParameterSet) -> bool {
	let reorder = sps
		.vui_parameters
		.as_ref()
		.and_then(|vui| vui.bitstream_restrictions.as_ref())
		.map(|restrictions| restrictions.max_num_reorder_frames);
	matches!(sps.pic_order_cnt, PicOrderCntType::TypeTwo) || reorder == Some(0)
}

/// Returns whether the pictures of the sequence an SPS NAL unit starts can come
/// out of decoding order, or `None` when the SPS cannot be read.
///
/// An H.264 Baseline sequence counts as in order too: it has no B slices, and
/// the openh264 backend already outputs it as it decodes.
#[cfg_attr(not(apple), allow(dead_code, reason = "only VideoToolbox asks before it decodes"))]
pub(super) fn reorders(codec: Codec, sps: &[u8]) -> Option<bool> {
	match codec {
		Codec::H264 => {
			let sps = parse_h264_sps(sps)?;
			Some(u8::from(sps.profile_idc) != BASELINE && !h264_rules_out_reordering(&sps))
		}
		Codec::H265 => {
			let sps = moq_mux::codec::h265::Sps::parse(sps).ok()?;
			Some(sps.max_num_reorder_pics()? > 0)
		}
		Codec::Av1 | Codec::Vp8 | Codec::Vp9 => None,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The SPS of the first access unit of an Annex-B fixture.
	fn first_sps(stream: &'static [u8]) -> Vec<u8> {
		let units = crate::decode::conformance::split(stream);
		let mut buf = units[0].payload.clone();
		let mut nals = moq_mux::codec::annexb::NalIterator::new(&mut buf);
		let mut all: Vec<_> = nals.by_ref().map(Result::unwrap).collect();
		all.extend(nals.flush().unwrap());
		all.into_iter()
			.find(|nal| nal[0] & 0x1f == 7)
			.expect("the first access unit carries an SPS")
			.to_vec()
	}

	/// Streams without B-frames read as in order, whichever way their SPS
	/// says so, and one with B-frames as reordering.
	#[test]
	fn h264_streams() {
		for (name, stream, expected) in [
			// libx264 High, three B-frames.
			(
				"bframes",
				&include_bytes!("../test_data/bframes_64x64_pattern_30f.h264")[..],
				true,
			),
			// libx264 Main without B-frames: picture order count type 2.
			(
				"main",
				&include_bytes!("../test_data/main_64x64_yellow_5f.h264")[..],
				false,
			),
			// moq-vaapi's Main: picture order count type 0, VUI `max_num_reorder_frames` 0.
			(
				"main_poc0",
				&include_bytes!("../test_data/main_poc0_64x64_pattern_5f.h264")[..],
				false,
			),
			// libx264 Constrained Baseline.
			(
				"baseline",
				&include_bytes!("../test_data/seq_64x64_pattern_5f.h264")[..],
				false,
			),
		] {
			assert_eq!(reorders(Codec::H264, &first_sps(stream)), Some(expected), "{name}");
		}
	}

	/// libx264's Main SPS with two B-frames, outside any fixture stream:
	/// picture order count type 0 and a VUI that allows two frames of
	/// reordering.
	#[test]
	fn h264_main_with_b_frames_reorders() {
		const X264_MAIN_BFRAMES: &[u8] = &[
			0x67, 0x4d, 0x40, 0x0a, 0xec, 0xa2, 0x13, 0x60, 0x22, 0x00, 0x00, 0x03, 0x00, 0x02, 0x00, 0x00, 0x03, 0x00,
			0x78, 0x1e, 0x24, 0x4b, 0x2c,
		];
		assert_eq!(reorders(Codec::H264, X264_MAIN_BFRAMES), Some(true));
	}

	/// H.265 reads `sps_max_num_reorder_pics`: x265's default GOP has B-frames,
	/// NVENC's low-latency one has none.
	#[test]
	fn h265_streams() {
		assert_eq!(reorders(Codec::H265, crate::decode::vui::SPS_HDR10), Some(true));
		assert_eq!(reorders(Codec::H265, crate::decode::vui::SPS_NVENC), Some(false));
	}

	/// An SPS that cannot be read leaves the answer unknown.
	#[test]
	fn unreadable_sps_is_unknown() {
		assert_eq!(reorders(Codec::H264, &[]), None);
		assert_eq!(reorders(Codec::H264, &[0x67, 0x64]), None);
		// A PPS is no SPS.
		assert_eq!(reorders(Codec::H264, &[0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0]), None);
		assert_eq!(reorders(Codec::H265, &[0x42, 0x01]), None);
		assert_eq!(reorders(Codec::Vp9, &[0x67]), None);
	}
}
