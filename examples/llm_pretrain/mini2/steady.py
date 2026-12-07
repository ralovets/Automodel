# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The pretraining recipe without the garbage collector's pauses.

A training process holds about a million tracked Python objects (compiled kernels and their guards, the
model, the data index), and a full collection scans them all: most of a second, about once in 80
microbatches. Under DDP a paused rank delays the update of every rank, so with 64 ranks about half of the
updates take 1.6 to 1.75 times as long as the others.

``SteadyRecipe`` runs one collection after ``freeze_after`` training microbatches and then freezes what is
alive: those objects are never scanned again. Garbage created later is still collected.

    recipe: examples.llm_pretrain.mini2.steady.SteadyRecipe
"""

import gc

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.recipes.llm import train_ft


class SteadyRecipe(train_ft.TrainFinetuneRecipeForNextTokenPrediction):
    """The pretraining recipe; the objects alive after the first microbatches leave the garbage collector's scans."""

    freeze_after = 200

    def _forward_backward_step(self, idx, batch, *, loss_buffer, num_label_tokens, num_batches, is_train=True):
        """Run the parent's step; freeze the collector's view once, after ``freeze_after`` training microbatches."""
        if is_train:
            self.train_microbatches = getattr(self, "train_microbatches", 0) + 1
            if self.train_microbatches == self.freeze_after:
                gc.collect()
                gc.freeze()
        return super()._forward_backward_step(
            idx,
            batch,
            loss_buffer=loss_buffer,
            num_label_tokens=num_label_tokens,
            num_batches=num_batches,
            is_train=is_train,
        )


def main() -> None:
    """Train from the launcher's arguments: ``-c <config.yaml>`` and recipe overrides."""
    recipe = SteadyRecipe(parse_args_and_load_config())
    recipe.setup()
    recipe.run_train_validation_loop()


if __name__ == "__main__":
    main()
