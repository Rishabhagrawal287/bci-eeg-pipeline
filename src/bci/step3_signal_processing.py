import mne

# Load sample EEG data
raw = mne.io.read_raw_fif(
    mne.datasets.sample.data_path() + "/MEG/sample/sample_audvis_raw.fif",
    preload=True
)

print(raw)