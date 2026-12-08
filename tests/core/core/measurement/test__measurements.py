import numpy
import pytest

from cellprofiler_core.measurement import Measurements


class TestMeasurements:
    def test_close(self):
        pass

    def test_flush(self):
        pass

    def test_file_contents(self):
        pass

    def test_initialize(self):
        pass

    def test_next_image_set(self):
        pass

    def test_image_set_count(self):
        pass

    def test_get_is_first_image(self):
        pass

    def test_set_is_first_image(self):
        pass

    def test_image_set_start_number(self):
        pass

    def test_has_image_set_start(self):
        pass

    def test_create_from_handles(self):
        pass

    def test_add_image_measurement(self):
        pass

    def test_add_experiment_measurement(self):
        pass

    def test_get_group_number(self):
        pass

    def test_set_group_number(self):
        pass

    def test_get_group_index(self):
        pass

    def test_set_group_index(self):
        pass

    def test_get_groupings(self):
        pass

    def test_get_relationship_hdf5_group(self):
        pass

    def test_add_relate_measurement(self):
        pass

    def test_get_relationship_groups(self):
        pass

    def test_get_relationships(self):
        pass

    def test_init_image_number_relationships(self):
        pass

    def test_update_image_number_relationships(self):
        pass

    def test_copy_relationships(self):
        pass

    def test_add_measurement(self):
        pass

    def test_remove_measurement(self):
        pass

    def test_clear(self):
        pass

    def test_get_object_names(self):
        pass

    def test_get_feature_names(self):
        pass

    def test_get_image_numbers(self):
        pass

    def test_reorder_image_measurements(self):
        pass

    def test_has_feature(self):
        pass

    def test_get_current_image_measurement(self):
        pass

    def test_get_current_measurement(self):
        pass

    def test_wrap_string(self):
        pass

    def test_unwrap_string(self):
        pass

    def test_get_measurement(self):
        pass

    def test_get_measurement_columns(self):
        pass

    def test_has_measurements(self):
        pass

    def test_has_current_measurements(self):
        pass

    def test_get_all_measurements(self):
        measurements = Measurements()
        try:
            for number, value in [(7, 1.5), (2, 3.5)]:
                measurements.add_measurement(
                    "Image", "Value", value, image_set_number=number
                )
            with pytest.warns(
                DeprecationWarning, match="get_all_measurements is deprecated"
            ):
                old = measurements.get_all_measurements("Image", "Value")
            current = measurements.get_measurement(
                "Image", "Value", measurements.get_image_numbers()
            )
            assert old.dtype == current.dtype
            assert old.shape == current.shape
            assert old.tobytes() == current.tobytes()
            numpy.testing.assert_array_equal(current, [3.5, 1.5])
        finally:
            measurements.close()

    def test_add_all_measurements(self):
        pass

    def test_get_experiment_measurement(self):
        pass

    def test_apply_metadata(self):
        pass

    def test_has_groups(self):
        pass

    def test_group_by_metadata(self):
        pass

    def test_match_metadata(self):
        pass

    def test_agg_ignore_object(self):
        pass

    def test_agg_ignore_feature(self):
        pass

    def test_compute_aggregate_measurements(self):
        pass

    def test_load_image_sets(self):
        pass

    def test_write_image_sets(self):
        pass

    def test_alter_path_for_create_batch(self):
        pass

    def test_write_path_mappings(self):
        pass

    def test_alter_url_post_create_batch(self):
        pass

    def test_image_number(self):
        pass

    def test_get_keys(self):
        pass

    def test_get_grouping_keys(self):
        pass

    def test_get_image(self):
        pass

    def test_get_providers(self):
        pass

    def test_get_image_provider(self):
        pass

    def test_remove_image_provider(self):
        pass

    def test_clear_image(self):
        pass

    def test_clear_cache(self):
        pass

    def test_get_names(self):
        pass

    def test_add(self):
        pass

    def test_set_channel_descriptors(self):
        pass

    def test_get_channel_descriptors(self):
        pass

    def test_get_channel_descriptor(self):
        pass

    def test_set_metadata_tags(self):
        pass

    def test_get_metadata_tags(self):
        pass

    def test_set_grouping_tags(self):
        pass

    def test_get_grouping_tags_or_metadata(self):
        pass
