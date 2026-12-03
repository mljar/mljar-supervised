"""Export a prediction app from an existing AutoML run; no training.

Install: python -m pip install 'mljar-supervised[apps]==1.4.0'
Example:
    python create_prediction_app.py AutoML_Titanic/automl --output Titanic_App
Run the printed Mercury command to open the app locally.
"""
import argparse
from pathlib import Path

from supervised import AutoML


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Complete saved AutoML results directory')
    parser.add_argument('--output', type=Path, required=True, help='New directory for the exported app')
    parser.add_argument('--title', default='MLJAR AutoML')
    args = parser.parse_args()
    model = AutoML(results_path=str(args.results.resolve()))
    app_path = model.app(path=str(args.output.resolve()), title=args.title)
    print(f'Keep the complete app directory: {app_path}')
    print('Use Ctrl+C to stop the local server after starting Mercury.')


if __name__ == '__main__':
    main()
