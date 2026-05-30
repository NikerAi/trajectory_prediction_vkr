from src.trajectory_prediction.models.architectures.cnn_cvae import CnnCvaeModel
from src.trajectory_prediction.data.dataloader import TrajectoryDataset, load_dataset
from src.trajectory_prediction.utils.set_seed import SetSeed
from src.trajectory_prediction.utils.model_utils import predict_test
from src.trajectory_prediction.utils.paths import DATA_DIR, ARTIFACTS_DIR
import torch
from torch.utils.data import DataLoader
import json
from pathlib import Path
import ast
import argparse


def test_model(
		model_dir_name: str = "pretrained_model",
		dataset_name: str = r"dataset.csv",
):
	"""
	Выполняет загрузку обученной модели и соответствующих параметров
	загружает тестовые данные и передает в predict_test

	Параметры
	----------
	model_dir_name : str, default=pretrained_model
	    Название директории, в которой сохранена обученная модель
	dataset_name : str, default=dataset.csv
		Название датасета
	"""
	full_data_path = DATA_DIR.joinpath(dataset_name)
	model_dir_path = ARTIFACTS_DIR.joinpath(model_dir_name)
	model_path = Path(model_dir_path).joinpath("cnn_cvae_model.pt")

	AGENT_TYPE_MAP = {"pedestrian": 1, "car": 2, "motorbike": 3, "cyclist": 4}

	model_data = torch.load(
		model_path,
		map_location="cpu",
		weights_only=False)

	model_state = model_data["model_state_dict"]
	params = model_data["params"]

	SetSeed(int(params["SEED"]))
	skip_frames = int(params["SKIP_FRAMES"])
	t_past = int(int(params["TOTAL_TIME_PAST_S"]) / (skip_frames / 30))
	t_future = int(int(params["TOTAL_TIME_FUTURE_S"]) / (skip_frames / 30))

	if torch.cuda.is_available() and params["DEVICE"] == "cuda":
		print(f"GPU доступна и используется для оценки качества модели")
		device = "cuda"
	else:
		print(f"GPU недоступна, CPU используется для оценки качества модели")
		device = "cpu"

	model = CnnCvaeModel(
		t_future=t_future,
		cnn_out_cnl=int(params["CNN_OUT_CNL"]),
		rnn_h_size=int(params["RNN_H_SIZE"]),
		rnn_layers=int(params["RNN_LAYERS"]),
		n_agent_types=int(params["N_AGENT_TYPES"]),
		embed_dim=int(params["EMBED_DIM"]),
		mlp_layers=int(params["MLP_LAYERS"]),
		mlp_hidden_dim=int(params["MLP_HIDDEN_DIM"]),
		mlp_dropout=float(params["MLP_DROPOUT"]),
		mha_num_heads=int(params["MHA_NUM_HEADS"]),
		mha_num_layers=int(params["MHA_NUM_LAYERS"]),
		mha_dropout=float(params["MHA_DROPOUT"]),
		use_attention=params.get("USE_ATTENTION", "False").lower() == "true",
		cvae_zdim=int(params["CVAE_ZDIM"]),
		use_rnn=params.get("USE_RNN", "False").lower() == "true",
		use_class_embedding=params.get("USE_CLASS_EMBEDDING", "False").lower() == "true",
		use_mlp=params.get("USE_MLP", "False").lower() == "true",
	).to(device)

	model.load_state_dict(model_state)

	df, test_df = load_dataset(
		data_path=full_data_path,
		drop_scenes=ast.literal_eval(params["DROP_SCENES"]),
		test_scenes=ast.literal_eval(params["TEST_SCENES"])
	)

	test_dataset = TrajectoryDataset(
		test_df,
		t_past=t_past,
		t_future=t_future,
		agents_max=int(params["N_AGENT_TYPES"]),
		agent_type_map=AGENT_TYPE_MAP,
		augment=params.get("AUGMENT", "False").lower() == "true",
		skip_frames=skip_frames,
	)

	test_dataset = DataLoader(
		test_dataset,
		batch_size=1,
		shuffle=False,
	)

	results = predict_test(model, test_dataset, best_k=6, device=device)
	with open(Path(model_dir_path).joinpath("test_results.json"), "w") as f:
		json.dump(results, f, default=lambda x: x.tolist())

	print("Результаты проверки модели на тестовом наборе:")
	for n, v in results["overall"].items():
		print(f"{n}: {round(v, 3)}")


if __name__ == "__main__":
	parser = argparse.ArgumentParser(
		description="Оценка обученной модели на тестовом наборе"
	)

	parser.add_argument(
		"--model_dir_name",
		type=str,
		default="pretrained_model",
		help="Директория с сохраненной моделью"
	)

	parser.add_argument(
		"--dataset_name",
		type=str,
		default="dataset.csv",
		help="Название датасета"
	)

	args = parser.parse_args()

	test_model(
		model_dir_name=args.model_dir_name,
		dataset_name=args.dataset_name
	)
