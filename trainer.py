from argparse import ArgumentParser
import json
from pathlib import Path
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.datasets import CustomImageDataset
from core.model import Resnet18


def run_epoch(model, data_loader, criterion, optimizer=None, device='cpu', is_test=False):
    model.train(not is_test)
    total_loss = correct = total = 0
    with torch.set_grad_enabled(not is_test):
        for data, target in tqdm(data_loader):
            data, target = data.to(device), target.to(device)
            if optimizer is not None and not is_test:
                optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            if optimizer is not None and not is_test:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * target.size(0)
            correct += (output.argmax(dim=1) == target).sum().item()
            total += target.size(0)
    return total_loss / total, correct / total


def train_model(model, train_loader, test_loader, epochs=10, lr=0.001,
                device='cpu', save_path='./weights/best_resnet18.pth'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = {key: [] for key in ('train_losses', 'train_accs', 'test_losses', 'test_accs')}
    best_acc = -1.0
    for epoch in range(epochs):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = run_epoch(model, test_loader, criterion, device=device, is_test=True)
        for key, value in zip(history, (train_loss, train_acc, test_loss, test_acc)):
            history[key].append(value)
        print(f'{epoch + 1}/{epochs} train loss={train_loss:.4f} acc={train_acc:.4f} '
              f'test loss={test_loss:.4f} acc={test_acc:.4f}', flush=True)
        if save_path is not None and test_acc > best_acc:
            best_acc = test_acc
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp')
            torch.save(model.state_dict(), temporary)
            temporary.replace(path)
    return history


def main():
    parser = ArgumentParser()
    parser.add_argument('--data-root', type=Path, default=Path('../lesson5_augmentations/data'))
    parser.add_argument('--sizes', type=int, nargs='+', choices=(224, 256, 384, 512),
                        default=(224, 256, 384, 512))
    parser.add_argument('--selection-split', choices=('val', 'test'), default='test')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--no-pretrained', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0:
        parser.error('Epochs, batch size, threads and learning rate must be positive')
    for split in {'train', 'test', args.selection_split}:
        if not (args.data_root / split).is_dir():
            parser.error(f'Missing Lesson 5 dataset directory: {args.data_root / split}')
    cuda = torch.cuda.is_available()
    device = ('cuda' if cuda else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not cuda:
        parser.error('CUDA is unavailable')
    torch.set_num_threads(args.threads)
    results = Path('results')
    results.mkdir(exist_ok=True)
    for size in args.sizes:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        train = CustomImageDataset(args.data_root / 'train', (size, size))
        test = CustomImageDataset(args.data_root / 'test', (size, size))
        selection = test if args.selection_split == 'test' else CustomImageDataset(
            args.data_root / args.selection_split, (size, size))
        if (min(len(train), len(test), len(selection)) == 0 or len(train.classes) < 2
                or train.classes != test.classes or train.classes != selection.classes):
            parser.error('Train and test must contain images and have the same class folders')
        batch_size = args.batch_size
        save_path = f'weights/best_resnet18_{size}.pth'
        model = Resnet18(len(train.classes), pretrained=not args.no_pretrained).to(device)
        history = train_model(model, DataLoader(train, batch_size=batch_size, shuffle=True),
                              DataLoader(selection, batch_size=batch_size), args.epochs, args.lr,
                              device, save_path)
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        final_loss, final_accuracy = run_epoch(
            model, DataLoader(test, batch_size=batch_size), nn.CrossEntropyLoss(),
            device=device, is_test=True)
        command = (f'python trainer.py --data-root "{args.data_root}" --sizes {size} '
                   f'--selection-split {args.selection_split} --epochs {args.epochs} --batch-size {batch_size} --lr {args.lr} '
                   f'--device {device} --threads {args.threads} --seed {args.seed}')
        if args.no_pretrained:
            command += ' --no-pretrained'
        settings = vars(args) | {'data_root': str(args.data_root), 'sizes': [size],
                                 'device': device, 'classes': train.classes,
                                 'train_images': len(train), 'test_images': len(test),
                                 'selection_images': len(selection), 'test_loss': final_loss,
                                 'test_accuracy': final_accuracy, 'weights': save_path,
                                 'command': command, 'history': history}
        (results / f'training_{size}.json').write_text(
            json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()


