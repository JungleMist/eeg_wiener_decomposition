"""Fit or apply a subject-grouped ECMAD/XGBoost input selector."""
import argparse
import json
from pathlib import Path

import joblib

from eeg_bg.config.settings import load_config
from eeg_bg.ecmad_classifier import run_stages
from eeg_bg.input_selection.dataset import ROOT
from eeg_bg.input_selection.model import predict_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','select','fit','evaluate','predict','all'])
    parser.add_argument('--config', type=Path, default=ROOT/'configs/ds003478_input_selection.yaml')
    parser.add_argument('--data-dir', type=Path, help='Dataset root, or CSV for the manifest adapter')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true', help='Use 10 original development subjects only')
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--input', type=Path, nargs='+', help='Unlabeled recordings of one subject')
    args = parser.parse_args()
    if args.stage == 'predict' and args.bundle:
        if not args.input:
            parser.error('predict requires --input')
        print(json.dumps(predict_records(joblib.load(args.bundle), args.input), indent=2))
        return
    loaded = load_config(args.config)
    out = args.output_dir or Path(loaded['paths']['results_dir'] + ('_smoke' if args.smoke else ''))
    if args.stage == 'predict':
        if not args.input:
            parser.error('predict requires --input')
        print(json.dumps(predict_records(joblib.load(out/'model.joblib'), args.input), indent=2))
        return
    if args.workers < 1:
        parser.error('workers must be positive')
    data = (args.data_dir or Path(loaded['paths']['data_root'])).expanduser().resolve()
    run_stages(loaded, data, out, args.stage, args.workers, args.smoke)


if __name__ == '__main__':
    main()
