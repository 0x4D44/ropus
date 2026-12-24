use ropus_tools_core::audio::resample::resample;

#[test]
fn short_resamples_keep_timing_and_tail() {
    for (input_frames, expected_frames) in [(882, 1920), (896, 1950), (897, 1953)] {
        let mut input = vec![0.0; 2 * input_frames];
        let impulse = input_frames / 4;
        input[2 * impulse] = 1.0;
        for frame in input_frames / 2..input_frames {
            input[2 * frame + 1] = 0.4;
        }

        let out = resample(&input, 22_050, 48_000, 2).unwrap();
        assert_eq!(out.len(), expected_frames * 2);
        let peak = (0..expected_frames)
            .max_by(|&a, &b| out[2 * a].abs().total_cmp(&out[2 * b].abs()))
            .unwrap();
        let expected_peak = (impulse as f64 * 48_000.0 / 22_050.0).round() as usize;
        assert!(peak.abs_diff(expected_peak) <= 2);
        assert!(out[2 * (expected_frames * 9 / 10) + 1] > 0.3);
    }
}
