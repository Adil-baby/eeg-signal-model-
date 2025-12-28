import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--ckpt', default='data/checkpoints/run_2025-12-24_09-12-36_high_effort/all models/model_1_best.pth')
args = parser.parse_args()

p = args.ckpt
ck = torch.load(p, map_location='cpu')
print('keys:', list(ck.keys()))
print('model_state is None?', ck.get('model_state') is None)
print('seed:', ck.get('seed'))
