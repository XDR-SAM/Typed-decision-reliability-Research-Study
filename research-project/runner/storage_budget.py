"""Budget measured fixed-shape checkpoints and whole-file archive packing."""
GIB=1024**3


def plan(best_bytes,generation_bytes,usable_bytes,archive_cap=18*GIB,run_count=21):
    if not 0<best_bytes<generation_bytes or usable_bytes<=0 or run_count!=21:raise ValueError('Invalid frozen-study capacity inputs')
    # Pinned model metadata establishes Laya as the largest parameter set.
    # Fixed heads add far less than 64 MiB; checkpoint/RNG/history serialization
    # receives another 256 MiB per generation. No neural setting is changed.
    selected_upper=best_bytes+64*1024**2
    generation_upper=generation_bytes+256*1024**2
    archive_available=archive_cap-4*1024**2  # Covers the transfer probe.
    slots=min(run_count,archive_available//selected_upper)
    local_selected=(run_count-slots)*selected_upper
    projected=local_selected+3*generation_upper+4*GIB+5*GIB
    return {'passed':projected<usable_bytes,'projected_local_bytes':projected,'usable_bytes':usable_bytes,
            'headroom_bytes':usable_bytes-projected,'selected_file_upper_bytes':selected_upper,
            'selected_total_upper_bytes':run_count*selected_upper,'archive_whole_file_slots':slots,
            'archive_whole_file_bytes':slots*selected_upper,'archive_cap_bytes':archive_cap,
            'three_active_generations_upper_bytes':3*generation_upper,
            'raw_predictions_and_analysis_reserve_bytes':4*GIB,'mandatory_free_reserve_bytes':5*GIB,
            'selected_serialization_margin_bytes':64*1024**2,'generation_serialization_margin_bytes':256*1024**2}
