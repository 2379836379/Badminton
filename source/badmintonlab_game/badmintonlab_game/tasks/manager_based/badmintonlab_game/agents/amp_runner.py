"""AMP checkpoint persistence for the installed RSL-RL runner API."""
import warnings
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner


class AMPOnPolicyRunner(OnPolicyRunner):
    def save(self, path: str, infos=None):
        # Same standard fields as OnPolicyRunner.save, plus the full AMP reward
        # model and normalization. Upload only after the complete file is written.
        checkpoint = {
            "model_state_dict": self.alg.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "infos": infos,
            **self.alg.discriminator_checkpoint(),
        }
        if self.alg.rnd:
            checkpoint["rnd_state_dict"] = self.alg.rnd.state_dict()
            checkpoint["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        target = Path(path)
        temporary = target.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(target)
        if self.logger_type in ("neptune", "wandb") and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def _expand_observation_state(self, saved_state: dict[str, torch.Tensor]) -> bool:
        """Append zero-initialized observation inputs when resuming an older policy."""
        current_state = self.alg.policy.state_dict()
        expandable_weights = {"actor.0.weight", "critic.0.weight"}
        expandable_stats = {
            "actor_obs_normalizer._mean",
            "actor_obs_normalizer._var",
            "actor_obs_normalizer._std",
            "critic_obs_normalizer._mean",
            "critic_obs_normalizer._var",
            "critic_obs_normalizer._std",
        }
        expanded = False
        for key, current in current_state.items():
            if key not in saved_state or saved_state[key].shape == current.shape:
                continue
            saved = saved_state[key]
            can_append = (
                key in expandable_weights | expandable_stats
                and saved.ndim == current.ndim
                and saved.shape[:-1] == current.shape[:-1]
                and saved.shape[-1] < current.shape[-1]
            )
            if not can_append:
                raise RuntimeError(
                    f"Checkpoint tensor {key} has shape {tuple(saved.shape)}, "
                    f"but the current model expects {tuple(current.shape)}."
                )
            if key in expandable_weights:
                migrated = torch.zeros_like(current)
            else:
                # Preserve the normalizer's neutral defaults for new inputs:
                # mean=0 and variance/std=1.
                migrated = current.clone()
            migrated[..., : saved.shape[-1]] = saved.to(device=migrated.device, dtype=migrated.dtype)
            saved_state[key] = migrated
            expanded = True
        return expanded

    def load(self, path: str, load_optimizer: bool = True, map_location=None, load_discriminator: bool = True):
        checkpoint = torch.load(path, weights_only=False, map_location=map_location or self.device)
        model_state = checkpoint["model_state_dict"]
        expanded = self._expand_observation_state(model_state)
        resumed_training = self.alg.policy.load_state_dict(model_state)
        optimizer_compatible = load_optimizer and resumed_training and not expanded
        if optimizer_compatible:
            self.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        elif expanded and load_optimizer:
            warnings.warn(
                "Expanded an older checkpoint for appended policy observations; "
                "optimizer moments were not restored because their input-layer shapes are incompatible.",
                stacklevel=2,
            )
        if resumed_training:
            self.current_learning_iteration = checkpoint["iter"]
        if load_discriminator and "amp_discriminator_state_dict" in checkpoint:
            saved_signature = checkpoint.get("amp_reference_signature")
            current_signature = self.alg.discriminator_checkpoint()["amp_reference_signature"]
            if saved_signature is None or saved_signature.get("files") != current_signature["files"]:
                warnings.warn(
                    "AMP reference clips changed; keeping the resumed policy and PPO optimizer, "
                    "but starting a fresh discriminator and AMP optimizer for the new clip set.",
                    stacklevel=2,
                )
            else:
                self.alg.load_discriminator_checkpoint(checkpoint, load_optimizer=optimizer_compatible)
                self.alg.set_discriminator_frozen(checkpoint.get("amp_freeze_discriminator", False))
        return checkpoint.get("infos")

    def train_mode(self):
        super().train_mode()
        self.alg.discriminator.train(not self.alg.amp_freeze_discriminator)

    def eval_mode(self):
        super().eval_mode()
        self.alg.discriminator.eval()
