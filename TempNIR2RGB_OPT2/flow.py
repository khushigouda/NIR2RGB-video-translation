import torch
import torch.nn as nn

from torchvision.models.optical_flow import (
    raft_large,
    Raft_Large_Weights,
)


class RAFTFlow(nn.Module):
    """
    Frozen RAFT wrapper.
    Input:
        prev_rgb : (B,3,H,W) in [0,1]
        curr_rgb : (B,3,H,W) in [0,1]

    Output:
        flow : (B,2,H,W)
    """

    def __init__(self, device):
        super().__init__()

        weights = Raft_Large_Weights.DEFAULT

        self.transforms = weights.transforms()

        self.model = raft_large(weights=weights).to(device)

        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, prev_rgb, curr_rgb):

        prev_rgb, curr_rgb = self.transforms(prev_rgb, curr_rgb)

        flow_predictions = self.model(prev_rgb, curr_rgb)

        flow = flow_predictions[-1]

        return flow