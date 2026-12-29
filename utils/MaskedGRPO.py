import torch
from trl import GRPOTrainer

class MaskedGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, mask_position="prefix", mask_fraction=0.25, **kwargs):
        assert mask_position in ["prefix", "suffix"]
        super().__init__(*args, **kwargs)
        self.mask_position = mask_position
        self.mask_fraction = mask_fraction

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "completion_mask" in inputs:
            completion_mask = inputs["completion_mask"]
            for i in range(completion_mask.size(0)):
                completion_indices = torch.where(completion_mask[i] == 1)[0]
                if len(completion_indices) <= 0: continue
                num_to_mask = int(len(completion_indices) * self.mask_fraction)
                if self.mask_position == "prefix":
                    mask_targets = completion_indices[:num_to_mask]
                elif self.mask_position == "suffix":
                    mask_targets = completion_indices[-num_to_mask:]
                inputs["completion_mask"][i, mask_targets] = 0
        return super().compute_loss(
            model, 
            inputs, 
            return_outputs=return_outputs, 
            num_items_in_batch=num_items_in_batch
        )
