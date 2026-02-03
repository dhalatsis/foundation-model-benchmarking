"""Tests for emg2qwerty datamodule wrapper."""

import pytest
from pathlib import Path


# Check if dataset is available for integration tests
QWERTY_DATA_DIR = Path("data/emg2qwerty")
HAS_QWERTY_DATA = QWERTY_DATA_DIR.exists() and any(QWERTY_DATA_DIR.glob("*.hdf5"))


class TestOriginalEmg2QwertyClasses:
    """Test the original emg2qwerty package classes."""

    def test_charset(self):
        from emg2qwerty.charset import charset

        cs = charset()
        assert len(cs) == 98  # Number of characters
        assert cs.num_classes == 99  # +1 for CTC blank
        assert cs.null_class == 98  # CTC blank index

    def test_transforms_import(self):
        from emg2qwerty.transforms import ToTensor

        transform = ToTensor()
        assert callable(transform)

    @pytest.mark.skipif(not HAS_QWERTY_DATA, reason="Dataset not available")
    def test_session_data(self):
        from emg2qwerty.data import EMGSessionData

        hdf5_files = list(QWERTY_DATA_DIR.glob("*.hdf5"))
        session = EMGSessionData(hdf5_files[0])
        assert len(session) > 0

    @pytest.mark.skipif(not HAS_QWERTY_DATA, reason="Dataset not available")
    def test_windowed_dataset(self):
        from emg2qwerty.data import WindowedEMGDataset
        from emg2qwerty.transforms import ToTensor

        hdf5_files = list(QWERTY_DATA_DIR.glob("*.hdf5"))
        ds = WindowedEMGDataset(
            hdf5_path=hdf5_files[0],
            window_length=2000,
            stride=500,
            transform=ToTensor(),
        )
        assert len(ds) > 0


class TestEMG2QwertyDataModule:
    """Test our DataModule wrapper."""

    def test_properties_without_data(self):
        from emgbench.datasets.emg2qwerty import EMG2QwertyDataModule

        dm = EMG2QwertyDataModule(data_dir="dummy_path")
        assert dm.num_emg_channels == 16
        assert dm.num_bands == 2
        assert dm.sample_rate == 2000
        assert dm.num_classes == 99  # 98 chars + 1 CTC blank

    @pytest.mark.skipif(not HAS_QWERTY_DATA, reason="Dataset not available")
    def test_setup_and_dataloaders(self):
        from emgbench.datasets.emg2qwerty import EMG2QwertyDataModule

        dm = EMG2QwertyDataModule(
            data_dir=str(QWERTY_DATA_DIR),
            window_length=2000,
            stride=500,
            batch_size=4,
            num_workers=0,
        )
        dm.setup()

        train_loader = dm.train_dataloader()
        emg, labels = next(iter(train_loader))

        # EMG should be (B, T, 2, 16) - batch, time, bands, channels
        assert emg.dim() == 4
        assert emg.shape[0] == 4  # batch
        assert emg.shape[1] == 2000  # time
        assert emg.shape[2] == 2  # left/right
        assert emg.shape[3] == 16  # channels


class TestQwertyMetrics:
    """Test evaluation metrics (these don't need the dataset)."""

    def test_levenshtein_distance(self):
        from emgbench.datasets.emg2qwerty.metrics import levenshtein_distance

        # Same strings
        assert levenshtein_distance("hello", "hello") == 0

        # One substitution
        assert levenshtein_distance("hello", "hallo") == 1

        # One deletion
        assert levenshtein_distance("hello", "helo") == 1

        # One insertion
        assert levenshtein_distance("hello", "helloo") == 1

        # Completely different
        assert levenshtein_distance("abc", "xyz") == 3

        # Empty strings
        assert levenshtein_distance("", "") == 0
        assert levenshtein_distance("abc", "") == 3
        assert levenshtein_distance("", "abc") == 3

    def test_character_error_rate(self):
        from emgbench.datasets.emg2qwerty import character_error_rate

        # Perfect prediction
        assert character_error_rate("hello", "hello") == 0.0

        # One error in 5 characters = 0.2
        assert character_error_rate("hallo", "hello") == pytest.approx(0.2)

        # All wrong
        assert character_error_rate("xxxxx", "hello") == pytest.approx(1.0)

        # Empty target
        assert character_error_rate("", "") == 0.0

    def test_word_error_rate(self):
        from emgbench.datasets.emg2qwerty import word_error_rate

        # Perfect prediction
        assert word_error_rate("hello world", "hello world") == 0.0

        # One word wrong out of 2
        assert word_error_rate("hello earth", "hello world") == pytest.approx(0.5)

        # All words wrong
        assert word_error_rate("foo bar", "hello world") == pytest.approx(1.0)

    def test_compute_qwerty_metrics(self):
        from emgbench.datasets.emg2qwerty import compute_qwerty_metrics

        metrics = compute_qwerty_metrics("hello world", "hello world")
        assert "cer" in metrics
        assert "wer" in metrics
        assert metrics["cer"] == 0.0
        assert metrics["wer"] == 0.0

    def test_batch_metrics(self):
        from emgbench.datasets.emg2qwerty import character_error_rate, word_error_rate

        predictions = ["hello", "world"]
        targets = ["hallo", "world"]

        # 1 error in 10 total characters
        cer = character_error_rate(predictions, targets)
        assert cer == pytest.approx(0.1)

        # 0 errors in 2 total words (both individual words match exactly)
        wer = word_error_rate(predictions, targets)
        assert wer == pytest.approx(0.5)  # "hallo" != "hello" so 1/2 words wrong
