import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torchvision.datasets import ImageFolder

from bastion import get_model, get_transforms

def train():
    model.train()

    total_loss = 0
    correct = 0
    for batch_id, (X, y) in enumerate(dataloader_train):
        X, y = X.to(device, non_blocking = True), y.to(device, non_blocking = True)

        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    total_loss /= len(dataloader_train)
    correct /= len(dataloader_train.dataset)

    print(f"Training: Average loss {total_loss:>0.3f}, {100 * correct:>0.1f}% correct")

def test():
    model.eval()

    total_loss = 0
    correct = 0
    correct_specific = [0, 0, 0, 0, 0]
    total_specific = [0, 0, 0, 0, 0]
    with torch.inference_mode():
        for batch_id, (X, y) in enumerate(dataloader_test):
            X, y = X.to(device, non_blocking = True), y.to(device, non_blocking = True)

            pred = model(X)
            loss = loss_fn(pred, y)

            total_loss += loss.item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

            for image in range(len(X)):
                if pred[image].argmax() == y[image]:
                    correct_specific[y[image]] += 1

                total_specific[y[image]] += 1

    total_loss /= len(dataloader_test)
    correct /= len(dataloader_test.dataset)
    print(f"Average loss {total_loss:>0.3f}, {100 * correct:>0.1f}% correct")

    correct_specific = list(a / b for a, b in zip(correct_specific, total_specific))
    print(f"Bridge: {correct_specific[0] * 100:>0.1f}%")
    print(f"Housing: {correct_specific[1] * 100:>0.1f}%")
    print(f"Stables: {correct_specific[2] * 100:>0.1f}%")
    print(f"Treasure: {correct_specific[3] * 100:>0.1f}%")
    print(f"Unknown: {correct_specific[4] * 100:>0.1f}%")

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model().to(device)

    transforms_train, transforms_test = get_transforms()

    data_train = ImageFolder("data/bastion/train/", transform = transforms_train)
    dataloader_train = DataLoader(data_train, batch_size = 64, shuffle = True, num_workers = 4, pin_memory = True, persistent_workers = True)

    data_test = ImageFolder("data/bastion/test/", transform = transforms_test)
    dataloader_test = DataLoader(data_test, batch_size = 64, num_workers = 4, pin_memory = True, persistent_workers = True)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.classifier.parameters(),
                "lr": 1e-3
            },
            {
                "params": model.features.parameters(),
                "lr": 1e-4
            }
        ],
        weight_decay = 1e-3
    )

    EPOCHS = 5
    # Decrease adjustments to weights in later epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = EPOCHS)

    test()
    for _ in range(EPOCHS):
        train()
        test()

        scheduler.step()

    torch.save(model.to("cpu").state_dict(), "bastion.pth")
