import torch.nn as nn
import torch
import numpy as np
from src.trajectory_prediction.utils.loss import cvae_loss
from src.trajectory_prediction.utils.model_utils import IdentityWithMask


class TrajectoryCNN(nn.Module):
	"""
	Сверточная нейронная сеть с сохранением временной размерности (без пуллинга)

	Параметры
	----------
	out_cnl : int, default = 128
	    Количетсво выходных каналов
	Возвращает
	-------
	x : Tensor
		Признаковый вектор (B*A, out_cnl, T)
	"""

	def __init__(self, out_cnl: int = 128):
		super().__init__()
		if np.log2(out_cnl) != int(np.log2(out_cnl)):
			raise ValueError('out_cnl must be a power of 2')
		self.layer_1_cnl = out_cnl // 4
		self.layer_2_cnl = out_cnl // 2
		self.layer_3_cnl = out_cnl

		self.net = nn.Sequential(
			nn.Conv1d(2, self.layer_1_cnl, 3, padding=1),
			self._gn(self.layer_1_cnl),
			nn.PReLU(),

			nn.Conv1d(self.layer_1_cnl, self.layer_2_cnl, 3, dilation=2, padding=2),
			self._gn(self.layer_2_cnl),
			nn.PReLU(),

			nn.Conv1d(self.layer_2_cnl, self.layer_3_cnl, 3, dilation=4, padding=4),
			self._gn(self.layer_3_cnl),
			nn.PReLU(),
		)

	@staticmethod
	def _gn(c):
		for g in [8, 4, 2, 1]:
			if c % g == 0:
				return nn.GroupNorm(g, c)

	def forward(self, x):
		if x.dim() == 4:
			B, A, T, D = x.shape
			x = x.reshape(B * A, T, D)  # → (B*A, T, 2)

		x = x.permute(0, 2, 1)  # (B*A, 2, T)
		x = self.net(x)  # (B*A, out_cnl, T)
		return x  # (B*A, out_cnl, T)


class AgentTypeEmbedding(nn.Module):
	"""
	Создает векторное представление клссов объектов

	Параметры
	----------
	num_types : int, default = 4
	    Количетсво классов
	embed_dim :  int, default = 16
		Размеронсть векторного представления
	Возвращает
	-------
	embedding : Tensor
		Векторное представление классов (B, T, A)
	"""

	def __init__(self, num_types: int = 4, embed_dim: int = 16):
		super().__init__()
		self.embed = nn.Embedding(num_types, embed_dim)
		nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
		self.scale = nn.Parameter(torch.ones(1) * 0.5)

	def forward(self, agent_type):
		embedding = self.embed(agent_type) * self.scale
		return embedding  # (B, T, A)


class MLP(nn.Module):
	"""
	Полносвязная нейронная сеть с остаточными связями

	Параметры
	----------
	dim : int, default = 128
		Размерность входного вектора
	hidden_dim :  int, default = 128
		Размеронсть скрытого слоя
	dropout : float, default = 0.1
		Регуляризация отключением нейронов

	Возвращает
	-------
	x : Tensor
		Смешанные абстрактные представления входных данных
	"""
	def __init__(self, dim: int = 128, hidden_dim: int = 256, dropout: float = 0.1):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(dim, hidden_dim),
			nn.LayerNorm(hidden_dim),
			nn.GELU(),
			nn.Dropout(dropout),
			nn.Linear(hidden_dim, dim),
			nn.Dropout(dropout)
		)

	def forward(self, x):
		return x + self.net(x)


class MLPStack(nn.Module):
	"""
	Позволяет задавть количетсво слоев MLP

	Параметры
	----------
	num_layers : int, default = 5
		Количетсво слоев
	dim :  int, default = 128
		Размеронсть входного вектора
	hidden_dim :  int, default = 256
		Размеронсть скрытого слоя
	dropout : float, default = 0.1
		Регуляризация отключением нейронов

	Возвращает
	-------
	x : Tensor
		Рузельтат работы n слоев MLP
	"""
	def __init__(self, num_layers: int = 5, dim: int = 128, hidden_dim: int = 256, dropout: float = 0.1):
		super().__init__()
		self.layers = nn.ModuleList([
			MLP(dim, hidden_dim, dropout)
			for _ in range(num_layers)
		])

	def forward(self, x):
		for layer in self.layers:
			x = layer(x)
		return x


class TrajectoryEncoder(nn.Module):
	"""
	Кодирует координатные траектории объектов при помощи комбинации
	CNN, LSTM, embedding-представлений типов объектов и MLP.

	Сначала входная последовательность координат обрабатывается
	сверточной сетью для извлечения локальных временных признаков.
	Затем признаки дополнительно агрегируются при помощи LSTM
	или глобального pooling. После этого к признанакам могут быть
	добавлены embedding-представления типа объекта. Финальное
	представление дополнительно обрабатывается стеком MLP.

	Параметры
	----------
	cnn_out_cnl : int, default = 128
		Количество выходных каналов CNN encoder.
	rnn_h_size : int, default = 128
		Размер скрытого состояния LSTM.
	rnn_layers : int, default = 1
		Количество слоев LSTM.
	n_agent_types : int, default = 4
		Количество типов объектов в датасете.
	embed_dim : int, default = 16
		Размерность embedding-представления типа объекта.
		Если embed_dim = 0, embedding не используется.
	mlp_layers : int, default = 5
		Количество слоев MLP.
	mlp_hidden_dim : int, default = 256
		Размерность скрытых слоев MLP.
	mlp_dropout : float, default = 0.1
		Вероятность dropout-регуляризации в MLP.
	agent_type_emb : nn.Module | None, default = None
		Внешний embedding-модуль типов объектов.
		Если None, embedding создается автоматически.
	use_rnn : bool, default = True
		Использовать ли LSTM для агрегации временных признаков.
	use_mlp : bool, default = True
		Использовать ли финальный MLP-блок.
	Возвращает
	-------
	h : Tensor
		Закодированное представление траектории формы
		(B * A, D), где:
			- B : размер batch
			- A : количество агентов
			- D : размерность итогового признакового пространства
	"""
	def __init__(
			self,
			cnn_out_cnl=128,
			rnn_h_size=128,
			rnn_layers=1,
			n_agent_types=4,
			embed_dim=16,
			mlp_layers=5,
			mlp_hidden_dim=256,
			mlp_dropout=0.1,
			agent_type_emb=None,
			use_rnn=True,
			use_mlp=True,
	):
		super().__init__()

		self.use_rnn = use_rnn
		self.use_mlp = use_mlp
		self.cnn_out_cnl = cnn_out_cnl
		self.rnn_h_size = rnn_h_size

		self.cnn = TrajectoryCNN(out_cnl=cnn_out_cnl)

		if use_rnn:
			self.lstm = nn.LSTM(input_size=cnn_out_cnl, hidden_size=rnn_h_size, num_layers=rnn_layers, batch_first=True)

		if embed_dim == 0:
			self.agent_type_emb = None
		elif agent_type_emb is None:
			self.agent_type_emb = AgentTypeEmbedding(
				num_types=n_agent_types + 1,
				embed_dim=embed_dim
			)
		else:
			self.agent_type_emb = agent_type_emb

		base_dim = rnn_h_size if use_rnn else cnn_out_cnl
		final_dim = base_dim + embed_dim

		if use_mlp:
			self.mlp_stack = MLPStack(num_layers=mlp_layers, dim=final_dim, hidden_dim=mlp_hidden_dim, dropout=mlp_dropout)

	def forward(self, traj, agent_type, mask=None):
		if agent_type.dim() == 2:
			agent_type = agent_type.reshape(-1)

		cnn_feat = self.cnn(traj)  # (B*A,C,T)
		rnn_input = cnn_feat.permute(0, 2, 1)  # (B*A,T,C)

		if self.use_rnn:
			_, (h_n, _) = self.lstm(rnn_input)
			feat = h_n[-1]
		else:
			feat = cnn_feat.mean(dim=-1)  # Пуллинг CNN

		if self.agent_type_emb is not None:
			type_emb = self.agent_type_emb(agent_type)
			h = torch.cat([feat, type_emb], dim=-1)
		else:
			h = feat

		if self.use_mlp:
			h = self.mlp_stack(h)

		return h


class InteractionEncoder(nn.Module):
	"""
	Трансформер для моделирования взаимодействий между агентами

	Параметры
	----------
	d_model : int, default = 144
		Размерность признакового пространства
	num_heads : int, default = 8
		Количество attention-head
	num_layers : int, default = 1
		Количество Transformer Encoder слоев
	dropout : float, default = 0.1
		Вероятность dropout-регуляризации

	Возвращает
	-------
	x : Tensor
		Признаки агентов с учетом межагентных взаимодействий (B, A, D).
	"""
	def __init__(self, d_model: int = 144, num_heads: int = 8, num_layers: int = 1, dropout: float =0.1):
		super().__init__()
		encoder_layer = nn.TransformerEncoderLayer(
			d_model=d_model,
			nhead=num_heads,
			dim_feedforward=d_model * 2,
			dropout=dropout,
			batch_first=True,
			norm_first=True
		)
		self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

	def forward(self, x, agent_mask):
		x = self.transformer(x, src_key_padding_mask=~agent_mask)
		return x


class CVAEEncoder(nn.Module):
	"""
	Условный вариационный автоэнкодер (CVAE), преобразует контекст
	траектории и будущие-признаки в параметры латентного распределения

	Параметры
	----------
	d_model : int, default = 144
		Размерность контекстного признакового пространства
	z_dim : int, default = 32
		Размерность латентного пространства
	y_dim : int, default = 144
		Размерность будущих-признаков

	Возвращает
	-------
	mu : Tensor
		Среднее латентного распределения (B * A, z_dim).

	logvar : Tensor
		Логарифм дисперсии латентного распределения (B * A, z_dim).
	"""
	def __init__(self, d_model: int = 144, z_dim: int = 32, y_dim: int = 144):
		super().__init__()
		self.net = nn.Sequential(
			nn.Linear(d_model + y_dim, 256),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(256, 256),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(256, 2 * z_dim)
		)
		self.min_logvar = -5.0
		self.max_logvar = 2.0

	def forward(self, h, y, mask=None):
		"""
		h: (B*A, d_model) - MHA признаки прошлых траекторий
		y: (B*A, y_dim) - признаки будущих траекторий
		mask: (B*A,) опционально
		"""
		num_mask = mask.float()
		x = torch.cat([h, y], dim=-1)  # (B*A, d_model + y_dim)
		mu, logvar = self.net(x).chunk(2, dim=-1)
		logvar = torch.clamp(logvar, self.min_logvar, self.max_logvar)

		if num_mask is not None:
			mu = mu * num_mask.unsqueeze(-1)
			logvar = logvar * num_mask.unsqueeze(-1) + (1 - num_mask.unsqueeze(-1)) * (-10.0)
		return mu, logvar


class CVAEDecoder(nn.Module):
	"""
	Декодер (CVAE), генерирующий будущую траекторию
	на основе контекстных признаков и латентного вектора

	Параметры
	----------
	d_model : int, default = 144
		Размерность контекстного признакового пространства
	z_dim : int, default = 32
		Размерность латентного пространства
	T_future : int, default = 12
		Количество предсказываемых временных шагов

	Возвращает
	-------
	traj : Tensor
		Предсказанная траектория (B * A, T_future, 2).
	"""

	def __init__(self, d_model: int = 144, z_dim: int = 32, t_future: int = 12):
		super().__init__()
		self.t_future = t_future
		self.net = nn.Sequential(
			nn.Linear(d_model + z_dim, 256),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(256, 256),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(256, t_future * 2)
		)

	def forward(self, h, z, mask=None):
		"""
		h: (B*A, d_model)
		z: (B*A, z_dim)
		"""
		x = torch.cat([h, z], dim=-1)  # (B*A, d_model + z_dim)
		out = self.net(x)  # (B*A, T_future*2)
		traj = out.view(-1, self.t_future, 2)

		if mask is not None:
			traj = traj * mask.unsqueeze(-1).unsqueeze(-1)
		return traj


class TrajectoryCVAE(nn.Module):
	"""
	Полная CVAE-модель для генерации будущих траекторий
	на основе контекстных признаков взаимодействия агентов

	Модель кодирует будущую-траекторию в латентное пространство,
	выполняет параметризацию и декодирует латентный
	вектор совместно с контекстными признаками в предсказание
	будущей траектории.

	Параметры
	----------
	d_model : int, default = 144
		Размерность контекстного признакового пространства
	z_dim : int, default = 32
		Размерность латентного пространства
	T_future : int, default = 12
		Количество предсказываемых временных шагов
	y_dim : int, default = 144
		Размерность будущих-признаков энкодера

	Возвращает
	-------
	pred_flat : Tensor
		Предсказанная будущая траектория (B * A, T_future, 2)

	mu : Tensor | None
		Среднее латентного распределения

	logvar : Tensor | None
		Логарифм дисперсии латентного распределения
	"""
	def __init__(
			self,
			d_model: int = 144,
			z_dim: int = 32,
			t_future: int = 12,
			y_dim: int = 144,
	):
		super().__init__()
		self.cvae_encoder = CVAEEncoder(d_model, z_dim, y_dim=y_dim)
		self.cvae_decoder = CVAEDecoder(d_model, z_dim, t_future)
		self.z_dim = z_dim
		self.t_future = t_future

	def reparameterize(self, mu, logvar):
		std = torch.exp(0.5 * logvar)
		eps = torch.randn_like(std)
		return mu + eps * std

	def forward(self, h_mha, future_traj, agent_mask, sample=False):
		"""
		h_mha: (B, A, d_model) - вывод MHA
		future_traj: (B, A, T_future, 2) или None
		agent_type: (B, A)
		agent_mask: (B, A) бинарная маска
		sample: bool - if True, сэмплирование из полкченного распределения (инференс)
		"""
		if not sample and future_traj is not None:
			mu, logvar = self.cvae_encoder(h_mha, future_traj, agent_mask)
			z = self.reparameterize(mu, logvar)
		else:
			z = torch.randn(h_mha.size(0), self.z_dim, device=h_mha.device)
			mu = logvar = None

		pred_flat = self.cvae_decoder(h_mha, z, agent_mask)

		return pred_flat, mu, logvar


class CnnCvaeModel(nn.Module):
	"""
	Полная CVAE-модель для мультимодального предсказания
	траекторий объектов с учетом межобъектных взаимодействий

	Архитектура включает:
		- энкодер прошлых траекторий,
		- Transformer-блок взаимодействий,
		- энкодер будущих траекторий,
		- латентное пространство CVAE,
		- декодер будущих траекторий.

	Параметры
	----------
	T_future : int, default = 5
		Количество предсказываемых временных шагов
	cnn_out_cnl : int, default = 128
		Количество выходных каналов CNN encoder
	rnn_h_size : int, default = 128
		Размер скрытого состояния LSTM
	rnn_layers : int, default = 1
		Количество слоев LSTM
	n_agent_types : int, default = 4
		Количество типов объектов
	embed_dim : int, default = 16
		Размерность embedding-представления класса объекта
	mlp_layers : int, default = 5
		Количество слоев MLP
	mlp_hidden_dim : int, default = 256
		Размерность скрытых слоев MLP
	mlp_dropout : float, default = 0.1
		Вероятность dropout-регуляризации
	mha_num_heads : int, default = 8
		Количество attention-head
	mha_num_layers : int, default = 1
		Количество Transformer энкодер слоев
	mha_dropout : float, default = 0.1
		Вероятность dropout внутри Transformer
	use_attention : bool, default = True
		Использовать ли interaction encoder
	use_rnn : bool, default = True
		Использовать ли LSTM encoder
	use_mlp : bool, default = True
		Использовать ли финальный MLP encoder
	use_class_embedding : bool, default = True
		Использовать ли embedding типов объектов
	cvae_zdim : int, default = 32
		Размерность латентного пространства CVAE

	Возвращает
	-------
	pred : Tensor
		Предсказанная будущая траектория (B, A, T_future, 2).
	mu : Tensor | None
		Среднее латентного распределения
	logvar : Tensor | None
		Логарифм дисперсии латентного распределения
	"""
	def __init__(
			self,
			t_future=5,
			cnn_out_cnl=128,
			rnn_h_size=128,
			rnn_layers=1,
			n_agent_types=4,
			embed_dim=16,
			mlp_layers=5,
			mlp_hidden_dim=256,
			mlp_dropout=0.1,
			mha_num_heads=8,
			mha_num_layers=1,
			mha_dropout=0.1,
			use_attention=True,
			use_rnn=True,
			use_mlp=True,
			use_class_embedding=True,
			cvae_zdim=32,
			):
		super().__init__()
		self.t_future = t_future
		self.use_rnn = use_rnn
		self.use_class_embedding = use_class_embedding
		self.use_mlp = use_mlp

		if use_class_embedding:
			self.agent_type_emb = AgentTypeEmbedding(
				num_types=n_agent_types + 1,
				embed_dim=embed_dim
			)
			effective_embed_dim = embed_dim
		else:
			self.agent_type_emb = None
			effective_embed_dim = 0

		self.final_size = rnn_h_size + effective_embed_dim

		# Энкодеры с одинаковыми эмбеддинг весами
		self.past_encoder = TrajectoryEncoder(
			cnn_out_cnl=cnn_out_cnl,
			rnn_h_size=rnn_h_size,
			rnn_layers=rnn_layers,
			n_agent_types=n_agent_types,
			embed_dim=effective_embed_dim,
			mlp_layers=mlp_layers,
			mlp_hidden_dim=mlp_hidden_dim,
			mlp_dropout=mlp_dropout,
			agent_type_emb=self.agent_type_emb,
			use_rnn=self.use_rnn,
			use_mlp=self.use_mlp

		)
		self.future_encoder = TrajectoryEncoder(
			cnn_out_cnl=cnn_out_cnl,
			rnn_h_size=rnn_h_size,
			rnn_layers=rnn_layers,
			n_agent_types=n_agent_types,
			embed_dim=effective_embed_dim,
			mlp_layers=mlp_layers,
			mlp_hidden_dim=mlp_hidden_dim,
			mlp_dropout=mlp_dropout,
			agent_type_emb=self.agent_type_emb,
			use_rnn=self.use_rnn,
			use_mlp=self.use_mlp
		)

		# Моделирование взаимодейсвтий только на прошлых траекториях
		if use_attention:
			self.mha = InteractionEncoder(
				d_model=self.final_size,
				num_heads=mha_num_heads,
				num_layers=mha_num_layers,
				dropout=mha_dropout
			)
		else:
			self.mha = IdentityWithMask()

		self.traj_cave = TrajectoryCVAE(
			d_model=self.final_size,
			z_dim=cvae_zdim,
			t_future=t_future,
			y_dim=self.final_size
		)

	def forward(self, past, future=None, agent_type=None, mask=None, sample=False):
		Bp, Ap, Tp, Dp = past.shape

		# ===== Кодирование прошлого + взаимодейсвтия =====
		past_features = self.past_encoder(past, agent_type, mask)  # (B*A, final_size)
		mha_input = past_features.reshape(Bp, Ap, -1)  # (B, A, final_size)
		past_attention = self.mha(mha_input, mask)  # (B, A, final_size)
		cvae_input_past = past_attention.view(Bp * Ap, -1)  # (B*A, final_size)
		cvae_input_mask = mask.view(Bp * Ap).float() if mask is not None else None

		if not sample and future is not None:
			# ===== Обучение =====
			Bf, Af, Tf, Df = future.shape

			future_features = self.future_encoder(future, agent_type, mask)  # (B*A, final_size)
			cvae_input_future = future_features.view(Bf * Af, -1)  # (B*A, final_size)

			mu_agents, logvar_agents = self.traj_cave.cvae_encoder(
				cvae_input_past,
				cvae_input_future,
				cvae_input_mask
			)  # (B*A, z_dim)

			mu_agents_3d = mu_agents.view(Bp, Ap, -1)  # (B, A, z_dim)
			logvar_agents_3d = logvar_agents.view(Bp, Ap, -1)  # (B, A, z_dim)
			mask_f = mask.float().unsqueeze(-1)  # (B, A, 1)
			n_valid = mask_f.sum(dim=1).clamp(min=1)  # (B, 1)

			mu_scene = (mu_agents_3d * mask_f).sum(dim=1) / n_valid  # (B, z_dim)
			logvar_scene = (logvar_agents_3d * mask_f).sum(dim=1) / n_valid  # (B, z_dim)
			z_scene = self.traj_cave.reparameterize(mu_scene, logvar_scene)  # (B, z_dim)
			z_flat = z_scene.unsqueeze(1).expand(Bp, Ap, -1).reshape(Bp * Ap, -1)  # (B*A, z_dim)
			pred = self.traj_cave.cvae_decoder(cvae_input_past, z_flat, cvae_input_mask)  # (B*A, T, 2)

			return pred.view(Bf, Af, Tf, 2), mu_scene, logvar_scene

		else:
			# ===== Инференс =====
			z_scene = torch.randn(Bp, self.traj_cave.z_dim, device=past.device)  # (B, z_dim)
			z_flat = z_scene.unsqueeze(1).expand(Bp, Ap, -1).reshape(Bp * Ap, -1)  # (B*A, z_dim)
			pred = self.traj_cave.cvae_decoder(cvae_input_past, z_flat, cvae_input_mask)  # (B*A, T, 2)

			return pred.view(Bp, Ap, self.t_future, 2), None, None

	def compute_loss(self, pred, target, mu, logvar, mask=None, kl_weight=1.0, free_bits=0.1):
		if mu is None or logvar is None:
			raise ValueError("mu/logvar требуются для расчета потерь")

		return cvae_loss(
			pred=pred,
			target=target,
			mu=mu,
			logvar=logvar,
			mask=mask,
			kl_weight=kl_weight,
			min_logvar=-5.0,
			max_logvar=2.0,
			free_bits=free_bits
		)