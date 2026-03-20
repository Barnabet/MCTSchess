"""Phase 1: Supervised training on human/engine games."""

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.model.network import ChessNet
from src.model.losses import ChessLoss
from src.data.dataset import ChessDataset
from src.training.trainer import Trainer
from src.utils.config import Config


def supervised_loss_fn(model, batch, device):
    """Compute loss for a supervised training batch."""
    boards, target_moves, target_values = batch
    boards = boards.to(device)
    target_moves = target_moves.to(device)
    target_values = target_values.to(device)

    policy_logits, value = model(boards)

    loss_fn = ChessLoss(value_weight=1.0)
    return loss_fn(policy_logits, value, target_moves, target_values)


def compute_policy_accuracy(model, dataloader, device, max_batches=50):
    """Compute top-1 policy accuracy on a dataset."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for i, (boards, target_moves, target_values) in enumerate(dataloader):
            if i >= max_batches:
                break
            boards = boards.to(device)
            target_moves = target_moves.to(device)

            policy_logits, _ = model(boards)
            preds = policy_logits.argmax(dim=-1)
            correct += (preds == target_moves).sum().item()
            total += len(target_moves)

    return correct / total if total > 0 else 0.0


def train_supervised(config: Config):
    """Run supervised training."""
    print(f"Loading dataset from {config.data_dir}...")
    dataset = ChessDataset(config.data_dir)
    print(f"Total positions: {len(dataset):,}")

    # Train/val split (95/5)
    val_size = max(1, int(len(dataset) * 0.05))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.supervised_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.supervised_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    # Model
    model = ChessNet(
        input_planes=config.input_planes,
        num_blocks=config.num_blocks,
        channels=config.channels,
        policy_planes=config.policy_planes,
    )
    print(f"Model parameters: {model.count_parameters():,}")

    # Optimizer & scheduler
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.supervised_lr,
        momentum=config.supervised_momentum,
        weight_decay=config.supervised_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=config.supervised_lr_milestones,
        gamma=config.supervised_lr_gamma,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=config.device,
        use_amp=config.use_amp,
        grad_clip_norm=config.grad_clip_norm,
        checkpoint_dir=config.checkpoint_dir,
        log_dir=config.log_dir,
        run_name="supervised",
    )

    # Training loop
    for epoch in range(config.supervised_epochs):
        model.train()
        epoch_losses = {"total": 0, "policy": 0, "value": 0}
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.supervised_epochs}")
        for batch in pbar:
            losses = trainer.train_step(batch, supervised_loss_fn)
            for k in epoch_losses:
                epoch_losses[k] += losses[k]
            num_batches += 1

            if num_batches % 100 == 0:
                trainer.log_metrics(losses, prefix="train")
                pbar.set_postfix({
                    "loss": f"{losses['total']:.4f}",
                    "p_loss": f"{losses['policy']:.4f}",
                    "v_loss": f"{losses['value']:.4f}",
                })

        # Epoch averages
        for k in epoch_losses:
            epoch_losses[k] /= max(num_batches, 1)

        # Validation
        val_acc = compute_policy_accuracy(model, val_loader, config.device)
        trainer.log_metrics({"policy_accuracy": val_acc}, prefix="val")
        trainer.log_metrics(epoch_losses, prefix="epoch")

        print(f"Epoch {epoch+1}: loss={epoch_losses['total']:.4f}, "
              f"policy_loss={epoch_losses['policy']:.4f}, "
              f"value_loss={epoch_losses['value']:.4f}, "
              f"val_accuracy={val_acc:.4f}, "
              f"lr={scheduler.get_last_lr()[0]:.6f}")

        # Checkpoint
        trainer.save_checkpoint(f"supervised_epoch_{epoch+1}", extra={"epoch": epoch + 1})
        scheduler.step()

    # Save final model
    trainer.save_checkpoint("supervised_final")
    print("Supervised training complete!")
    return model
