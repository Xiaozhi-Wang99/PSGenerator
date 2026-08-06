import os
import pickle
import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.loader import DataLoader as PyGDataLoader

from utils_classify import calc_molecular_features, build_pyg_graph, VectorDataset, PSGCN, BiCAM_PS, DNNModel, CNNModel, save_metrics, ML_params

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def find_file(model_dir, model_name, exts=['.joblib', '.pt', '.json']):
    candidates = [
        f'{model_name}_best_model',
        f'{model_name}'
    ]
    for cand in candidates:
        for ext in exts:
            path = os.path.join(model_dir, cand + ext)
            if os.path.exists(path):
                return path
    return None


def main():
    test_path = './data/test.csv'
    model_dir = './model_path/models_classifier/'
    output_txt = './Results/classification_metrics.txt'
    batch_size = 16

    if os.path.exists(output_txt):
        os.remove(output_txt)

    print(f"Loading test data from {test_path}...")
    df = pd.read_csv(test_path)
    smiles_list = df.iloc[:, 0].values
    y_true = df.iloc[:, 1].values.astype(int)

    print("Generating molecular fingerprints & physical descriptors...")
    raw_fps = calc_molecular_features(smiles_list)

    scaler_path = find_file(model_dir, 'standard_scaler', exts=['.joblib'])
    if not scaler_path:
        scaler_path = os.path.join(model_dir, 'Classification_standard_scaler.joblib')

    scaler = joblib.load(scaler_path)
    if hasattr(scaler, 'feature_names_in_'):
        df_raw_fps = pd.DataFrame(raw_fps, columns=scaler.feature_names_in_)
        scaled_fps = scaler.transform(df_raw_fps)
    else:
        scaled_fps = scaler.transform(raw_fps)

    ml_models = ['RF', 'XGBoost', 'KNN', 'SVC']
    for model_name in ml_models:
        model_path = find_file(model_dir, model_name, exts=['.joblib', '.json'])

        if not model_path:
            print(f"Warning: Model file for [{model_name}] not found in {model_dir}")
            continue

        clf = None
        try:
            clf = joblib.load(model_path)
        except Exception as e:
            print(f"Warning: joblib.load failed for [{model_name}]: {e}")

        if clf is None and model_name == 'XGBoost' and model_path.endswith(('.json')):
            try:
                from xgboost import XGBClassifier
                clf = XGBClassifier(**ML_params['XGBoost'])
                clf.load_model(model_path)
            except Exception as e:
                print(f"Warning: XGBoost load_model failed: {e}")

        if clf is not None:
            try:
                try:
                    y_probs = clf.predict_proba(scaled_fps)
                except (AttributeError, NotImplementedError):
                    decision = clf.decision_function(scaled_fps)
                    prob_1 = 1 / (1 + np.exp(-decision))
                    y_probs = np.column_stack([1 - prob_1, prob_1])

                save_metrics(y_true, y_probs, model_name, output_txt)
            except Exception as e:
                print(f"Error predicting with [{model_name}]: {e}")

    dl_configs = {
        'DNN': (DNNModel(), False),
        'CNN': (CNNModel(), True)
    }

    for model_name, (model, is_cnn) in dl_configs.items():
        weight_path = find_file(model_dir, model_name, exts=['.pt', '.pth'])
        if weight_path and os.path.exists(weight_path):
            try:
                dataset = VectorDataset(scaled_fps, y_true, is_cnn=is_cnn)
                loader = TorchDataLoader(dataset, batch_size=batch_size, shuffle=False)

                model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
                model.to(DEVICE).eval()

                y_probs_list = []
                with torch.no_grad():
                    for x_batch, _ in loader:
                        x_batch = x_batch.to(DEVICE)
                        out = model(x_batch)
                        probs = F.softmax(out, dim=1).cpu().numpy()
                        y_probs_list.append(probs)

                y_probs = np.vstack(y_probs_list)
                save_metrics(y_true, y_probs, model_name, output_txt)
            except Exception as e:
                print(f"Error evaluating [{model_name}]: {e}")
        else:
            print(f"Warning: Model weight for [{model_name}] not found in {model_dir}")

    gcn_configs = {
        '1-PS-GCN': PSGCN(),
        'BiCAM-PS': BiCAM_PS()
    }

    pyg_data_list = [build_pyg_graph(s, y, fp) for s, y, fp in zip(smiles_list, y_true, scaled_fps)]
    pyg_loader = PyGDataLoader(pyg_data_list, batch_size=batch_size, shuffle=False)

    for gcn_name, gcn_model in gcn_configs.items():
        weight_path = find_file(model_dir, gcn_name, exts=['.pt', '.pth'])
        if weight_path and os.path.exists(weight_path):
            try:
                gcn_model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
                gcn_model.to(DEVICE).eval()

                y_probs_list = []
                with torch.no_grad():
                    for batch in pyg_loader:
                        batch = batch.to(DEVICE)
                        out, _ = gcn_model(batch)
                        probs = F.softmax(out, dim=1).cpu().numpy()
                        y_probs_list.append(probs)

                y_probs = np.vstack(y_probs_list)
                save_metrics(y_true, y_probs, gcn_name, output_txt)
            except Exception as e:
                print(f"Error evaluating [{gcn_name}]: {e}")
        else:
            print(f"Warning: Model weight for [{gcn_name}] not found in {model_dir}")


if __name__ == '__main__':
    main()