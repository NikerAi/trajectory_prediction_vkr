from dotenv import load_dotenv
from src.trajectory_prediction.models.architectures.cnn_cvae import CnnCvaeModel
from src.trajectory_prediction.data.dataloader import TrajectoryDataset, load_dataset
from src.trajectory_prediction.utils.set_seed import SetSeed
from src.trajectory_prediction.utils.model_utils import train_final_model
from src.trajectory_prediction.utils.paths import DATA_DIR, PARAMS_DIR
import os
import torch
from torch.utils.data import DataLoader
import json
from torchinfo import summary
import argparse


def train(dataset_name: str = r"dataset.csv", params_name: str = r".env.params"):
	"""
	Выполняет создание модели, загрузку данных и передачу параметров обучения

	Параметры
	----------
	dataset_name : str, default=dataset.csv
	    Название датасета в папке data
	params_name : str, default=.env.params
	     Название файла с параметрами для обучения
	"""

	full_data_path = DATA_DIR.joinpath(dataset_name)
	params_full_path = PARAMS_DIR.joinpath(params_name)

	load_dotenv(params_full_path)
	SetSeed(int(os.getenv("SEED")))

	skip_frames = int(os.getenv("SKIP_FRAMES"))
	t_past = int(int(os.getenv("TOTAL_TIME_PAST_S")) / (skip_frames / 30))
	t_future = int(int(os.getenv("TOTAL_TIME_FUTURE_S")) / (skip_frames / 30))
	device = os.getenv("DEVICE")

	if device == "cuda" and not torch.cuda.is_available():
		print(f"GPU недоступна, используется CPU для обучения")
		device = "cpu"
	else:
		print(f"GPU доступна и используется для обучения")

	model = CnnCvaeModel(
		t_future=t_future,
		cnn_out_cnl=int(os.getenv("CNN_OUT_CNL")),
		rnn_h_size=int(os.getenv("RNN_H_SIZE")),
		rnn_layers=int(os.getenv("RNN_LAYERS")),
		n_agent_types=int(os.getenv("N_AGENT_TYPES")),
		embed_dim=int(os.getenv("EMBED_DIM")),
		mlp_layers=int(os.getenv("MLP_LAYERS")),
		mlp_hidden_dim=int(os.getenv("MLP_HIDDEN_DIM")),
		mlp_dropout=float(os.getenv("MLP_DROPOUT")),
		mha_num_heads=int(os.getenv("MHA_NUM_HEADS")),
		mha_num_layers=int(os.getenv("MHA_NUM_LAYERS")),
		mha_dropout=float(os.getenv("MHA_DROPOUT")),
		use_attention=os.getenv("USE_ATTENTION", "False").lower() == "true",
		cvae_zdim=int(os.getenv("CVAE_ZDIM")),
		use_rnn=os.getenv("USE_RNN", "False").lower() == "true",
		use_class_embedding=os.getenv("USE_CLASS_EMBEDDING", "False").lower() == "true",
		use_mlp=os.getenv("USE_MLP", "False").lower() == "true",
	).to(device)

	optimizer = torch.optim.AdamW(
		model.parameters(),
		lr=float(os.getenv("LR")),
		weight_decay=float(os.getenv("WEIGHT_DECAY")),
		betas=tuple(json.loads(os.getenv("BETAS")))
	)

	print(f"Модель имеет {summary(model).trainable_params} обучаемых параметров")

	df, test_df = load_dataset(
		data_path=full_data_path,
		drop_scenes=tuple(json.loads(os.getenv("DROP_SCENES"))),
		test_scenes=tuple(json.loads(os.getenv("TEST_SCENES")))
	)

	AGENT_TYPE_MAP = {
		"pedestrian": 1,
		"car": 2,
		"motorbike": 3,
		"cyclist": 4
	}

	train_dataset = TrajectoryDataset(
		df,
		t_past=t_past,
		t_future=t_future,
		agents_max=int(os.getenv("N_AGENT_TYPES")),
		agent_type_map=AGENT_TYPE_MAP,
		augment=os.getenv("AUGMENT", "False").lower() == "true",
		skip_frames=skip_frames,
	)

	train_loader = DataLoader(
		train_dataset,
		batch_size=int(os.getenv("BATCH_SIZE")),
		shuffle=True,
	)

	model_path = train_final_model(
		model=model,
		train_data=train_loader,
		optimizer=optimizer,
		num_epochs=int(os.getenv("NUM_EPOCHS")),
		device=device,
		save_dir=os.getenv("SAVE_DIR"),
		use_physics_loss=os.getenv("USE_PHYSICS_LOSS", "False").lower() == "true",
		max_phys_weight=float(os.getenv("MAX_PHYS_WEIGHT")),
		max_jerk=float(os.getenv("MAX_JERK")),
		dt=skip_frames/30,
		free_bits=float(os.getenv("FREE_BITS")),
		max_kl_weight=float(os.getenv("MAX_KL_WEIGHT")),
		kl_warmup=int(os.getenv("KL_WARMUP")),
		verbose=int(os.getenv("VERBOSE")),
		params_name=params_name
		)

	print(f"Модель была сохранена в {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Обучение модели предсказания траекторий"
    )

    parser.add_argument(
        "--dataset_name",
        type=str,
        default="dataset.csv",
        help="Название CSV-файла с датасетом"
    )

    parser.add_argument(
        "--params_name",
        type=str,
        default=".env.params",
        help="Название файла с параметрами обучения"
    )

    args = parser.parse_args()

    train(
        dataset_name=args.dataset_name,
        params_name=args.params_name
    )
