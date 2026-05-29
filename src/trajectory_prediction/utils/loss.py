import torch
import torch.nn.functional as F


def cvae_loss(
		pred,
		target,
		mu,
		logvar,
		mask=None,
		kl_weight=1.0,
		min_logvar=-5.0,
		max_logvar=2.0,
		free_bits=0.1):
	"""
	Функция потерь для условного вариационного энкодера (CVAE).

	Объединяет реконструкционные потери и дивергенцию Кульбака-Лейблера
	с регуляризацией дисперсии и отклонением от нормального распределения free bits

	Параметры
	----------
	pred : Tensor
	    Предсказания модели [B, T, A, 2]
	target : Tensor
	     Эталонные значения координат [B, T, A, 2]
	mu : Tensor
	    Средние значения латентного распределения q(z|x,y) [B, latent_dim]
	logvar : Tensor
		Дисперсия логнормального распределения латентного распределения q(z|x,y) [B, latent_dim]
	mask : Tensor, optional
		Бинарная маска реальных объектов для игнорирования нулевых объектов [B, A]
	kl_weight : float, default=1.0
	    Вес КЛ-дивергенции
	min_logvar : float, default=-5.0
	    Нижний порог предсказанного значения дисперсии логнормального распределения
	max_logvar : float, default=2.0
	    Верхний порог предсказанного значения дисперсии логнормального распределения
	free_bits : float, default=0.1
	    Минимальный вклад КЛ-дивергенции на каждую латентную компоненту для предотвращения коллапс.

	Возвращает
	-------
	loss : Tensor
	    Значение потерь CVAE
	recon_loss : Tensor
	    Реконструкционные потери
	kl_loss : Tensor
	    Потери КЛ-дивергенции
	"""
	B, A, T, _ = target.shape

	# Реконструкционные потери — для каждого объекта, бинарная маска
	recon_loss = torch.norm(pred - target, dim=-1)  # (B, A, T)
	if mask is not None:
		recon_loss = (recon_loss * mask.unsqueeze(-1)).sum() / (mask.sum() * T + 1e-6)
	else:
		recon_loss = recon_loss.mean()

	# KL потери
	logvar = torch.clamp(logvar, min_logvar, max_logvar)
	kl_elementwise = -0.5 * (1 + logvar - mu.pow(2) - torch.exp(logvar))
	kl_loss = kl_elementwise.sum(dim=-1).mean()

	# Free bits
	kl_per_dim = kl_loss / mu.shape[1]
	kl_clipped = torch.clamp(kl_per_dim - free_bits, min=0.0) * mu.shape[1]

	total_loss = recon_loss + kl_weight * kl_clipped
	return total_loss, recon_loss, kl_loss


def physics_loss(
		pred_abs: torch.Tensor,
		dt: float = 0.1,
		max_jerk: float = 3.0):
	"""
	Физические потреи, заставляющие сглаживать движение

	Параметры
	----------
	pred_abs : Tensor
	    Абсолютные предсказания модели [B, T, A, 2]
	dt : int, default=0.1
	     Временной шаг между кадрами
	max_jerk : float, default=3.0
		Максимальное значение рывка при движении, обычно 1-5 м/с^3

	Возвращает
	-------
	Комбинированные взвешанные физические потери
	"""
	T = pred_abs.size(2)

	# Скорость: первая производная (B, A, T-1, 2)
	vel = (pred_abs[:, :, 1:, :] - pred_abs[:, :, :-1, :]) / dt

	# Ускорнение: вторая производная (B, A, T-2, 2)
	accel = (vel[:, :, 1:, :] - vel[:, :, :-1, :]) / dt

	# Рывок: третья производная (B, A, T-3, 2)
	jerk = (accel[:, :, 1:, :] - accel[:, :, :-1, :]) / dt

	# Штраф за превышение порога рывка
	jerk_mag = torch.norm(jerk, dim=-1)  # (B, A, T-3)
	jerk_violation = F.relu(jerk_mag - max_jerk).mean()

	# Поощряет плавное ускорение
	accel_change = torch.norm(accel[:, :, 1:, :] - accel[:, :, :-1, :], dim=-1).mean()

	return jerk_violation + 0.1 * accel_change
