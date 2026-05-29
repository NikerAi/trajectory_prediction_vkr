import pandas as pd
from torch.utils.data import Dataset
import torch
import numpy as np


class TrajectoryDataset(Dataset):
	"""
	PyTorch датасет для задачи предсказания траектории.
	Создает обучающие последовательности заданной длины.

	Параметры
	----------
	df : pd.DataFrame, default=None
	    Входные данные в формате датасета, содержащие:
		    frame : номер кадра в сцене
		    agent_id : уникальный номер объекта в сцене
		    agent_type : тип объекта
		    scene_id : название сцены
		    ym : продольная координата в декартовой системе координат
		    xm : поперечная координата в декартовой системе координат
	t_past : int, default=8
	    Количетсво прошлых точек во входных данных
	t_future : int, default=12
	    Количество будущих точек для предсказания
	agents_max : int, default=10
	    Максимальное количество объектов для одной последовательности
	agent_type_map : dict, default=None
	    Словарь типов объектов и их численного обозначения
	augment : bool, default=False
	    Применение аугментации путем вращения
	use_all_data : bool, default=False
	    Определяет будут ли применяться пропущенные кадры
	skip_frames : int, default=3
	    Параметр дискретизации данных

	Возвращает
	-------
	tuple, содержащий :
		torch.tensor(past_rel) прошлые относительные координаты
		torch.tensor(future_rel) будущие относительные координаты
		torch.tensor(agent_type) типы объектов
		torch.tensor(mask) маска присутствия объекта
		torch.tensor(anchor_point) последняя точка наблюдения для объекта
		torch.tensor(full_traj_abs) все координаты абсолютной траектории
	"""
	def __init__(
			self,
			df: pd.DataFrame = None,
			t_past: int = 8,
			t_future: int = 12,
			agents_max: int = 10,
			agent_type_map: dict = None,
			augment: bool = False,
			use_all_data: bool = False,
			skip_frames: int = 3):
		self.T_past = t_past
		self.T_future = t_future
		self.A = agents_max
		self.agent_type_map = agent_type_map
		self.samples = []
		self.total_frames = t_past + t_future
		self.augment = augment
		self.use_all_data = use_all_data
		self.skip_frames = skip_frames

		df = df.sort_values(["scene_id", "frame", "agent_id"])

		for scene_id, scene_data in df.groupby("scene_id"):
			if use_all_data:
				for start in range(skip_frames):
					valid_frames = scene_data["frame"].unique()[start::self.skip_frames]
					scene_df = scene_data[scene_data["frame"].isin(valid_frames)].copy()
					scene_df["frame"] = scene_df["frame"].replace({j: i for i, j in enumerate(valid_frames)})
					for f in scene_df["frame"].unique():
						self._construct_sequence(scene_df, f)
			else:
				valid_frames = scene_data["frame"].unique()[::self.skip_frames]
				scene_df = scene_data[scene_data["frame"].isin(valid_frames)].copy()
				scene_df["frame"] = scene_df["frame"].replace({j: i for i, j in enumerate(valid_frames)})
				for f in scene_df["frame"].unique():
					self._construct_sequence(scene_df, f)

	def _construct_sequence(self, df, f):
		window = df[df["frame"].between(f, self.total_frames + f, inclusive="left")]
		if window["frame"].nunique() < self.total_frames:
			return

		anchor_point = np.zeros((self.A, 2), dtype=np.float32)
		past_rel = np.zeros((self.A, self.T_past, 2), dtype=np.float32)
		future_rel = np.zeros((self.A, self.T_future, 2), dtype=np.float32)
		agent_type = np.zeros((self.A,), dtype=np.int64)
		mask = np.zeros((self.A,), dtype=np.bool_)
		full_traj_abs = np.zeros((self.A, self.total_frames, 2), dtype=np.float32)

		ind_counter = 0
		for aid in window["agent_id"].unique():
			if ind_counter >= self.A:
				break

			g = window[window["agent_id"] == aid].sort_values("frame")
			xy = g[["ym", "xm"]].values

			if len(xy) < self.total_frames or np.any(np.isnan(xy)):
				continue

			ref_point = xy[self.T_past - 1]
			anchor_point[ind_counter] = ref_point
			past_rel[ind_counter] = xy[:self.T_past] - ref_point
			future_rel[ind_counter] = xy[self.T_past:] - ref_point
			agent_type[ind_counter] = self.agent_type_map.get(g["agent_type"].iloc[0], 0)
			mask[ind_counter] = True
			full_traj_abs[ind_counter] = xy
			ind_counter += 1

		if mask.sum() > 0:
			self.samples.append((past_rel, future_rel, agent_type, mask, anchor_point, full_traj_abs))

	def __len__(self):
		return len(self.samples)

	def __getitem__(self, idx):
		past_rel, future_rel, agent_type, mask, anchor_point, full_traj_abs = self.samples[idx]

		if self.augment and np.random.rand() < 0.5:
			theta = np.random.uniform(-np.pi, np.pi)
			c, s = np.cos(theta), np.sin(theta)
			rot_mat = np.array([[c, -s], [s, c]], dtype=np.float32)

			past_rel = past_rel @ rot_mat.T
			future_rel = future_rel @ rot_mat.T
			anchor_point = anchor_point @ rot_mat.T
			full_traj_abs = full_traj_abs @ rot_mat.T

		return (
			torch.tensor(past_rel),
			torch.tensor(future_rel),
			torch.tensor(agent_type),
			torch.tensor(mask),
			torch.tensor(anchor_point),
			torch.tensor(full_traj_abs),
		)


def load_dataset(data_path, drop_scenes, test_scenes):
	df = pd.read_csv(data_path)
	if drop_scenes is not None:
		try:
			df.drop(df[df["scene_id"].isin(drop_scenes)].index, axis=0, inplace=True)
		except Exception as e:
			print(e)
	if test_scenes is not None:
		test_df = df[df["scene_id"].isin(test_scenes)]
		df = df.drop(df[df["scene_id"].isin(test_scenes)].index, axis=0)
		return df, test_df

	return df
