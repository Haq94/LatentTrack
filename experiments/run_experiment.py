import argparse, yaml, time
import torch


from ..data.synthetic_e1 import SyntheticE1
# from ..data.jena_loader import JenaHourly


# TODO: import models, trainers, fairness ledger


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default='configs/baselines.yaml')
    ap.add_argument('--dataset', type=str, default='E1')
    args = ap.parse_args()


    cfg = yaml.safe_load(open(args.config))
    # TODO: instantiate dataset, model(s), trainer, run training+eval, log ledger
    print('Loaded config:', list(cfg['models'].keys()))


if __name__ == '__main__':
    main()