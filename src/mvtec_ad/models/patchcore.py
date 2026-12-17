"""PatchCore (Milestone 3).

Idea: pretrained CNN features of good-image patches go into a memory bank.
A test patch's anomaly score is its distance to the nearest patch in the bank.
Paper: Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.
"""


class PatchCore:
    def fit(self, train_loader):
        # TODO(M3): extract mid-level features, build (and subsample) the memory bank
        raise NotImplementedError

    def predict(self, images):
        # TODO(M3): nearest-neighbour distances -> anomaly map + image score
        raise NotImplementedError
