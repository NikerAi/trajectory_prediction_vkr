import torch.nn as nn
import torch
import os
import time
from src.trajectory_prediction.utils.loss import physics_loss
from datetime import datetime
import json
import numpy as np
from dotenv import dotenv_values
from src.trajectory_prediction.utils.paths import PARAMS_DIR, ARTIFACTS_DIR


class IdentityWithMask(nn.Module):
	"""
	Возвращает входные данные
	"""
	def forward(self, x, mask=None):
		return x


def rel_to_abs(rel: torch.Tensor, anchor: torch.Tensor):
	"""
	Кновертация относительных координат в абсолютные

	Параметры
	----------
	rel : Tensor
	    Относительные координаты [B, T, A, 2]
	anchor : Tensor
	     Координаты последней наблюдаемой позиции [B, 1, A, 2]
	max_jerk : float, default=3.0
		Максимальное значение рывка при движении, обычно 1-5 м/с^3
	"""
	return rel + anchor.unsqueeze(2)


def get_weight(epoch: int, warmup_epochs: int = 40, max_weight: float = 0.8):
	"""
	Рассчитывает вес гиперпараметра динамически в зависимости от номера эпохи

	Параметры
	----------
	epoch : int
	    Номер эпохи
	warmup_epochs : int, default=40
	     Количетсво эпох для разогрева
	max_weight : float, default=0.8
		Максимальное значение веса

	Возвращает
	-------
	Вес для текущей эпохи
	"""
	if epoch < warmup_epochs:
		return min(0.01 + epoch * 0.02, max_weight)
	else:
		return max_weight


def train_final_model(
		model: torch.nn.Module,
		train_data: torch.utils.data.DataLoader,
		optimizer: torch.optim.Optimizer,
		num_epochs: int = 100,
		device: str | torch.device = "cpu",
		save_dir: str = "artifacts",
		use_physics_loss: bool = False,
		max_phys_weight: float = 0.5,
		max_jerk: float = 3.0,
		dt: float = 0.2,
		free_bits: float = 0.2,
		max_kl_weight: float = 0.6,
		kl_warmup: int = 20,
		verbose: int = 0,
		params_name: str = ".env.params",
	):
	"""
	Обучение финальной версии модели предсказания траекторий

	Функция выполняет полный цикл обучения модели и сохранение модели с историей обучения

	Параметры
	----------
	model : torch.nn.Module
	    Модель предсказания траекторий
	train_data : torch.utils.data.DataLoader
	    DataLoader с обучающими батчами
	optimizer : torch.optim.Optimizer
	    Оптимизатор для обновления параметров модели
	num_epochs : int, default=100
	    Количество эпох обучения
	device : str | torch.device, default="cpu"
	    Устройство для обучения модели
	save_dir : str, default="artifacts"
	    Директория для сохранения артефактов обучения
	    и итоговых чекпоинтов
	use_physics_loss : bool, default=False
	    Использовать ли физическую регуляризацию траекторий
	max_phys_weight : float, default=0.5
	    Максимальный вес physics loss после warmup
	max_jerk : float, default=3.0
	    Максимально допустимый jerk при вычислении
	    physics loss
	dt : float, default=0.2
	    Временной шаг между точками траектории в секундах
	free_bits : float, default=0.2
	    Минимальный вклад KL-дивергенции для предотвращения
	    posterior collapse
	max_kl_weight : float, default=0.6
	    Максимальный вес KL-дивергенции после warmup
	kl_warmup : int, default=20
	    Количество эпох для плавного увеличения
	    веса KL-дивергенции и physics loss
	verbose : int, default=0
	    Частота вывода логов обучения
	    Если 0 — вывод отключен
	params_name : str, default=.env.params
		Название файла, содержащего параметры

	Возвращает
	-------
	final_model_path : str
	    Путь к сохраненному итоговому чекпоинту модели
	"""
	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	full_dir_name = ARTIFACTS_DIR.joinpath(f"{timestamp}")
	os.makedirs(full_dir_name, exist_ok=True)

	print_every = int(verbose) if verbose else 0

	history_keys = [
		'epoch', 'train_total_loss', 'train_recon_loss', 'train_kl_loss',
		'train_kl_weight', 'epoch_time'
	]
	if use_physics_loss:
		history_keys.extend(['train_phys_loss'])

	history = {key: [] for key in history_keys}

	if print_every:
		print(f"Starting final training for {num_epochs} epochs...")
		print(f"Device: {device} | Save dir: {full_dir_name}")
		if use_physics_loss:
			print(f"Physics loss: ENABLED (weight={max_phys_weight}, dt={dt}s)")
		else:
			print("Physics loss: DISABLED")

	for epoch in range(num_epochs):
		model.train()

		kl_weight = get_weight(
			epoch,
			warmup_epochs=kl_warmup,
			max_weight=max_kl_weight
		)

		phys_weight = get_weight(
			epoch,
			warmup_epochs=kl_warmup,
			max_weight=max_phys_weight
		)

		total_loss_meter = []
		recon_loss_meter = []
		kl_loss_meter = []
		phys_loss_meter = [] if use_physics_loss else None
		collapse_warnings = 0

		start_time = time.time()

		for batch in train_data:
			past = batch[0].to(device)
			future = batch[1].to(device)
			agent_type = batch[2].to(device)
			mask = batch[3].to(device)
			anchor_point = batch[4].to(device)
			full_traj_abs = batch[5].to(device)

			pred_deltas, mu, logvar = model(
				past,
				future,
				agent_type,
				mask,
				sample=False
			)

			total_loss, recon_loss, kl_loss = model.compute_loss(
				pred=pred_deltas,
				target=future,
				mu=mu,
				logvar=logvar,
				mask=mask,
				kl_weight=kl_weight,
				free_bits=free_bits
			)

			phys_loss = torch.tensor(0.0, device=device)

			if use_physics_loss:
				pred_abs = rel_to_abs(pred_deltas, anchor_point)
				phys_loss = physics_loss(
					pred_abs,
					dt=dt,
					max_jerk=max_jerk
				)
				total_loss = total_loss + phys_weight * phys_loss

			optimizer.zero_grad()
			total_loss.backward()
			torch.nn.utils.clip_grad_norm_(
				model.parameters(),
				max_norm=1.0
			)
			optimizer.step()

			total_loss_meter.append(total_loss.item())
			recon_loss_meter.append(recon_loss.item())
			kl_loss_meter.append(kl_loss.item())

			if use_physics_loss:
				phys_loss_meter.append(phys_loss.item())

			kl_ratio = kl_loss.item() / (recon_loss.item() + 1e-8)
			if kl_ratio < 0.05:
				collapse_warnings += 1

		if collapse_warnings > 0 and print_every:
			print(
				f"Батчей с риском апостериорного коллапса: {collapse_warnings}"
			)

		train_time = time.time() - start_time

		# ================= Вывод =================
		should_print = print_every and (epoch + 1) % print_every == 0

		if should_print:
			print(f"\nEpoch {epoch + 1}/{num_epochs} | KL weight: {kl_weight:.2f}")
			print(
				f"  Train loss: {np.mean(total_loss_meter):.4f} "
				f"(recon: {np.mean(recon_loss_meter):.4f}, "
				f"KL: {np.mean(kl_loss_meter):.4f})"
			)
			if use_physics_loss:
				print(f"  Physics loss: {np.mean(phys_loss_meter):.4f}")

		# ================= История =================
		history['epoch'].append(epoch + 1)
		history['train_total_loss'].append(total_loss_meter)
		history['train_recon_loss'].append(recon_loss_meter)
		history['train_kl_loss'].append(kl_loss_meter)
		history['train_kl_weight'].append(kl_weight)
		history['epoch_time'].append(train_time)

		if use_physics_loss:
			history['train_phys_loss'].append(phys_loss_meter)

		with open(os.path.join(full_dir_name, "training_history.json"), "w") as f:
			json.dump(history, f, indent=2)

	# ================= Сохранение модели =================
	final_model_path = full_dir_name.joinpath("cnn_cvae_model.pt")
	torch.save({
		"model_state_dict": model.state_dict(),
		"optimizer_state_dict": optimizer.state_dict(),
		"params": dotenv_values(PARAMS_DIR.joinpath(params_name)),
	}, final_model_path)

	return final_model_path


def predict_test(
		model: torch.nn.Module,
		test_loader: torch.utils.data.DataLoader,
		best_k: int = 6,
		device: str = "cpu",
	):
	"""
	Выполняет оценку модели на тестовом наборе данных для каждой последовательности

	Параметры
	----------
	model : torch.nn.Module
	    Модель предсказания траекторий
	test_loader : torch.utils.data.DataLoader
		Данные для тестирования
	best_k : int, default=6
		Количетсво предсказываемых траекторий для каждого объекта
	device : str, default=cpu
		Устройство для обучения модели

	Возвращает
	-------
    results: Словарь, содержащий:
		- 'overall': {
			'minADE': float,
			'minFDE': float,
			'minADE_std': float,
			'minFDE_std': float,
			'total_inference_time': float,
			'avg_inference_time': float
		  }
		- 'scenes': Список словарей для каждой последовательности, содержащий:
			'scene_id': str or int (if provided)
			'minADE_agents': np.array (A,) minADE per valid agent
			'minFDE_agents': np.array (A,) minFDE per valid agent
			'predictions_abs': np.array (A, K, T, 2) absolute predictions
			'ground_truth_abs': np.array (A, T, 2) absolute GT
			'mask': np.array (A,) validity mask
			'inference_time': float (seconds for this scene)
			'agent_types': np.array (A,) agent type IDs
	"""
	model.eval()
	scene_results = []
	total_inference_time = 0.0

	with torch.no_grad():
		for batch_idx, batch in enumerate(test_loader):
			past = batch[0].to(device)  # (1, A, T_past, 2)
			future_deltas = batch[1].to(device)  # (1, A, T_future, 2)
			agent_type = batch[2].to(device)  # (1, A)
			mask = batch[3].to(device)  # (1, A)
			anchor_point = batch[4].to(device)  # (1, A, 2)
			full_traj_abs = batch[5].to(device)  # (1, A, T_total, 2)

			B, A, T_future, _ = future_deltas.shape
			assert B == 1, "Размер батча должен быть 1 для оценки каждой последовательности"

			# ===== Замер времени =====
			torch.cuda.synchronize() if device == "cuda" else None
			infer_start = time.perf_counter()

			# Генерация k траекторйи
			all_pred_deltas = []
			for _ in range(best_k):
				pred_k, _, _ = model(past, None, agent_type, mask, sample=True)
				all_pred_deltas.append(pred_k)
			all_pred_deltas = torch.stack(all_pred_deltas, dim=2)  # (1, A, K, T_future, 2)

			torch.cuda.synchronize() if device == "cuda" else None
			infer_time = time.perf_counter() - infer_start
			total_inference_time += infer_time

			# ===== Конвертация в абсолютные значения =====
			gt_abs = rel_to_abs(future_deltas, anchor_point)  # (1, A, T_future, 2)

			pred_abs_list = []
			for k in range(best_k):
				pred_k_deltas = all_pred_deltas[:, :, k, :, :]  # (1, A, T_future, 2)
				pred_k_abs = rel_to_abs(pred_k_deltas, anchor_point)  # (1, A, T_future, 2)
				pred_abs_list.append(pred_k_abs.unsqueeze(2))  # (1, A, 1, T_future, 2)
			pred_abs = torch.cat(pred_abs_list, dim=2)  # (1, A, K, T_future, 2)

			# ===== Расчет метрик =====
			ade = torch.norm(pred_abs - gt_abs.unsqueeze(2), dim=-1).mean(dim=-1)  # (1, A, K)

			fde = torch.norm(pred_abs[:, :, :, -1, :] - gt_abs[:, :, -1, :].unsqueeze(2), dim=-1)  # (1, A, K)

			# Лучшее значение метрики
			min_ade_per_agent = ade.min(dim=-1)[0].squeeze(0)  # (A,)
			min_fde_per_agent = fde.min(dim=-1)[0].squeeze(0)  # (A,)

			# Применение маски объектов
			mask_1d = mask.squeeze(0)  # (A,)
			min_ade_per_agent = min_ade_per_agent.where(mask_1d, torch.tensor(float('nan'), device=device))
			min_fde_per_agent = min_fde_per_agent.where(mask_1d, torch.tensor(float('nan'), device=device))
			past_abs = rel_to_abs(past, anchor_point)

			# ===== Результаты для каждой последовательности =====
			scene_result = {
				'scene_id': f"scene_{batch_idx}",
				'minADE_agents': min_ade_per_agent.cpu().numpy(),  # (A,) with NaNs for invalid
				'minFDE_agents': min_fde_per_agent.cpu().numpy(),  # (A,) with NaNs for invalid
				'predictions_abs': pred_abs.squeeze(0).cpu().numpy(),  # (A, K, T_future, 2)
				'ground_truth_abs': gt_abs.squeeze(0).cpu().numpy(),  # (A, T_future, 2)
				'past_abs': past_abs,
				'mask': mask_1d.cpu().numpy(),  # (A,) boolean
				'agent_types': agent_type.squeeze(0).cpu().numpy(),  # (A,)
				'inference_time': infer_time,  # seconds
				'num_valid_agents': mask_1d.sum().item()
			}
			scene_results.append(scene_result)

	# ===== Расчет общей метрики =====
	all_min_ades = np.concatenate([res['minADE_agents'][res['mask']] for res in scene_results])
	all_min_fdes = np.concatenate([res['minFDE_agents'][res['mask']] for res in scene_results])

	overall_metrics = {
		'minADE': float(np.mean(all_min_ades)),
		'minFDE': float(np.mean(all_min_fdes)),
		'minADE_std': float(np.std(all_min_ades)),
		'minFDE_std': float(np.std(all_min_fdes)),
		'total_inference_time': total_inference_time,
		'avg_inference_time': total_inference_time / len(scene_results),
		'num_scenes': len(scene_results),
		'num_agents': len(all_min_ades)
	}

	return {
		'overall': overall_metrics,
		'scenes': scene_results
	}
