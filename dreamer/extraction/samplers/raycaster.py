"""
Guide-ray raycaster behind :class:`~dreamer.extraction.samplers.raycast_sampler.RaycastPipelineSampler`: random
walks on the unit sphere inside the conditioned cone give continuous guide directions, and each guide ray is walked
outward and rounded onto the integer lattice to collect primitive directions.
"""
import scipy.optimize as opt
from numba import njit, prange
import time
from dreamer.utils.rand import np
from dreamer.utils.logger import Logger


@njit(parallel=True)
def _raycast(d_orig, d_flat, Z_int, B, continuous_rays, R_max, t_step=0.1, max_per_ray=5):
    """
    Walks each guide ray ``t * v`` for ``t = 1, 1 + t_step, ...  <= R_max``, rounds it to an integer ``z``, and
    records ``Z_int @ z`` when ``z`` is non-zero, inside the closed cone ``B z <= 1e-9``, primitive, and different
    from the ray's previous record; at most ``max_per_ray`` records per ray. Rays run in parallel (no RNG).
    :param d_orig: Dimension of the original space.
    :param d_flat: Dimension of the sampling space.
    :param Z_int: ``(d_orig, d_flat)`` integer basis.
    :param B: ``(m, d_flat)`` inequality matrix.
    :param continuous_rays: ``(n, d_flat)`` unit guide directions.
    :param R_max: Largest ray parameter ``t``.
    :param t_step: Increment of ``t``.
    :param max_per_ray: Maximum records per ray.
    :return: ``(buffer, counts)``: an ``(n * max_per_ray, d_orig)`` buffer where ray ``i`` owns rows
        ``[i * max_per_ray, i * max_per_ray + counts[i])``.
    """
    num_rays = len(continuous_rays)
    m = len(B)

    # Pre-allocate the maximum possible size.
    harvest_buffer = np.zeros((num_rays * max_per_ray, d_orig), dtype=np.int64)
    # Track how many points EACH ray found independently
    ray_counts = np.zeros(num_rays, dtype=np.int32)

    # Launch parallel threads!
    for r_idx in prange(num_rays):
        v_dir = continuous_rays[r_idx]
        base_idx = r_idx * max_per_ray  # The exact memory lane for this specific ray
        hits = 0

        t = 1.0
        while t <= R_max:
            p = t * v_dir

            z = np.zeros(d_flat, dtype=np.int64)
            is_origin = True
            for j in range(d_flat):
                val = int(np.round(p[j]))
                z[j] = val
                if val != 0:
                    is_origin = False

            if is_origin:
                t += t_step
                continue

            valid = True
            for i in range(m):
                val = 0.0
                for j in range(d_flat):
                    val += B[i, j] * z[j]
                if val > 1e-9:
                    valid = False
                    break

            if valid:
                v_real = np.zeros(d_orig, dtype=np.int64)
                for i in range(d_orig):
                    for j in range(d_flat):
                        v_real[i] += Z_int[i, j] * z[j]

                a = abs(v_real[0])
                for i in range(1, d_orig):
                    b = abs(v_real[i])
                    while b:
                        a, b = b, a % b

                if a == 1:
                    is_new = True
                    if hits > 0:
                        prev = harvest_buffer[base_idx + hits - 1]
                        match = True
                        for dim in range(d_orig):
                            if prev[dim] != v_real[dim]:
                                match = False
                                break
                        if match:
                            is_new = False

                    if is_new:
                        harvest_buffer[base_idx + hits] = v_real
                        hits += 1

                        if hits >= max_per_ray:
                            break
            t += t_step
        ray_counts[r_idx] = hits    # Lock in this thread's count

    return harvest_buffer, ray_counts


# NOTE: serial (`@njit`, not `parallel=True`).  These guide-ray walks DRAW RANDOM
# NUMBERS, and numba's RNG is process-global; running the chains across `prange`
# threads makes the stream depend on thread scheduling => non-reproducible.  Per the
# project rule "do not parallelize code that needs randomness", the chains run in a
# serial `range` loop seeded once via `rng_seed`.  The heavy, RNG-free `_raycast`
# kernel below stays `parallel=True`.
@njit
def _guide_rays_mcmc(d_flat, B, start_pos, target_rays, mix_steps=200, rng_seed=-1):
    """
    Generates guide directions with 16 hit-and-run chains in the cone ``B z <= 0``, each step projected back to the
    unit sphere (steps capped at ±100); every chain burns in 1000 steps, then records a direction every
    ``mix_steps`` steps.
    :param d_flat: Dimension of the sampling space.
    :param B: ``(m, d_flat)`` inequality matrix.
    :param start_pos: Interior start point (normalised to the sphere).
    :param target_rays: Number of directions to return.
    :param mix_steps: Steps between recorded directions.
    :param rng_seed: If ``>= 0``, seeds numba's RNG.
    :return: ``(target_rays, d_flat)`` unit directions.
    """
    if rng_seed >= 0:
        np.random.seed(rng_seed)
    rays = np.zeros((target_rays, d_flat), dtype=np.float64)
    m = len(B)
    num_chains = 16
    rays_per_chain = (target_rays // num_chains) + 1

    for chain_idx in range(num_chains):
        pos = start_pos.copy()
        start_norm = 0.0
        for k in range(d_flat):
            start_norm += pos[k]*pos[k]
        if start_norm > 0:
            start_norm = np.sqrt(start_norm)
            for k in range(d_flat):
                pos[k] /= start_norm

        for _ in range(1000):   # Burn-in
            v = np.random.randn(d_flat)
            norm_v = 0.0
            for j in range(d_flat):
                norm_v += v[j]*v[j]
            norm_v = np.sqrt(norm_v)
            for j in range(d_flat):
                v[j] /= norm_v

            # Standard Hit-and-Run on Hyperplanes
            t_min, t_max = -1e9, 1e9
            for j in range(m):
                dot_v = 0.0
                dot_p = 0.0
                for k in range(d_flat):
                    dot_v += B[j, k] * v[k]
                    dot_p += B[j, k] * pos[k]
                if dot_v > 1e-9:
                    t = -dot_p / dot_v
                    if t < t_max:
                        t_max = t
                elif dot_v < -1e-9:
                    t = -dot_p / dot_v
                    if t > t_min:
                        t_min = t

            # Cap maximum jump to prevent pure infinity drift in fully open cones
            if t_max > 100.0:
                t_max = 100.0
            if t_min < -100.0:
                t_min = -100.0

            if t_max > t_min:
                t_step = np.random.uniform(t_min, t_max)
                for k in range(d_flat):
                    pos[k] += t_step * v[k]
            else:
                for k in range(d_flat):
                    pos[k] *= 0.99

            # Project back to the unit sphere after the jump
            norm_pos = 0.0
            for k in range(d_flat):
                norm_pos += pos[k]*pos[k]
            if norm_pos > 0:
                norm_pos = np.sqrt(norm_pos)
                for k in range(d_flat):
                    pos[k] /= norm_pos

        # Record Breadcrumbs
        for i in range(rays_per_chain):
            global_idx = chain_idx * rays_per_chain + i
            if global_idx >= target_rays:
                break

            for _ in range(mix_steps):
                v = np.random.randn(d_flat)
                norm_v = 0.0
                for j in range(d_flat):
                    norm_v += v[j]*v[j]
                norm_v = np.sqrt(norm_v)
                for j in range(d_flat):
                    v[j] /= norm_v

                t_min, t_max = -1e9, 1e9
                for j in range(m):
                    dot_v = 0.0
                    dot_p = 0.0
                    for k in range(d_flat):
                        dot_v += B[j, k] * v[k]
                        dot_p += B[j, k] * pos[k]
                    if dot_v > 1e-9:
                        t = -dot_p / dot_v
                        if t < t_max:
                            t_max = t
                    elif dot_v < -1e-9:
                        t = -dot_p / dot_v
                        if t > t_min:
                            t_min = t

                if t_max > 100.0:
                    t_max = 100.0
                if t_min < -100.0:
                    t_min = -100.0

                if t_max > t_min:
                    t_step = np.random.uniform(t_min, t_max)
                    for k in range(d_flat):
                        pos[k] += t_step * v[k]
                else:
                    for k in range(d_flat):
                        pos[k] *= 0.99

                # Project back to a sphere
                norm_pos = 0.0
                for k in range(d_flat):
                    norm_pos += pos[k]*pos[k]
                if norm_pos > 0:
                    norm_pos = np.sqrt(norm_pos)
                    for k in range(d_flat):
                        pos[k] /= norm_pos

            for k in range(d_flat):
                rays[global_idx, k] = pos[k]

    return rays


# Serial + seeded for reproducibility — see the note on ``_guide_rays_mcmc``.
@njit
def _guide_rays_mhs(d_flat, B, start_pos, target_rays, mix_steps=200, rng_seed=-1):
    """
    Generates guide directions with 16 Metropolis chains on the unit sphere: Gaussian proposals with a random
    scale (0.5, 0.1, 0.01 or 0.001), accepted iff they stay in the cone ``B z <= 0``; 1000 burn-in steps, then a
    direction every ``mix_steps`` steps.
    :param d_flat: Dimension of the sampling space.
    :param B: ``(m, d_flat)`` inequality matrix.
    :param start_pos: Interior start point (normalised to the sphere).
    :param target_rays: Number of directions to return.
    :param mix_steps: Steps between recorded directions.
    :param rng_seed: If ``>= 0``, seeds numba's RNG.
    :return: ``(target_rays, d_flat)`` unit directions.
    """
    if rng_seed >= 0:
        np.random.seed(rng_seed)
    rays = np.zeros((target_rays, d_flat), dtype=np.float64)
    m = len(B)
    num_chains = 16
    rays_per_chain = (target_rays // num_chains) + 1

    for chain_idx in range(num_chains):
        # Initialize walker exactly on the sphere surface
        pos = start_pos.copy()
        new_pos = np.zeros(d_flat, dtype=np.float64)

        start_norm = 0.0
        for k in range(d_flat):
            start_norm += pos[k]*pos[k]
        if start_norm > 0:
            start_norm = np.sqrt(start_norm)
            for k in range(d_flat):
                pos[k] /= start_norm

        # Total steps = Burn-in + (Number of rays * Mix steps)
        total_steps = 1000 + rays_per_chain * mix_steps
        ray_count = 0

        for step_idx in range(total_steps):
            # Adaptive Multi-Scale Jump
            rand_val = np.random.rand()
            if rand_val < 0.2:
                sigma = 0.5      # Big jump (Sweeps wide 2D cones)
            elif rand_val < 0.5:
                sigma = 0.1    # Medium jump
            elif rand_val < 0.8:
                sigma = 0.01   # Small jump (Navigates 15D Needles)
            else:
                sigma = 0.001                 # Micro jump (Survives 15D Pancakes)

            # Propose a new step on the surface of the sphere
            norm_new = 0.0
            for k in range(d_flat):
                new_pos[k] = pos[k] + sigma * np.random.randn()
                norm_new += new_pos[k] * new_pos[k]

            norm_new = np.sqrt(norm_new)
            for k in range(d_flat):
                new_pos[k] /= norm_new

            # Check boundaries (Hyperplanes)
            valid = True
            for j in range(m):
                dot_val = 0.0
                for k in range(d_flat):
                    dot_val += B[j, k] * new_pos[k]
                if dot_val > 1e-9:
                    valid = False
                    break

            # Metropolis-Hastings Rule: Accept if valid, stay in place if invalid
            if valid:
                for k in range(d_flat):
                    pos[k] = new_pos[k]

            # Record Breadcrumb
            if step_idx >= 1000 and (step_idx - 1000) % mix_steps == 0:
                global_idx = chain_idx * rays_per_chain + ray_count
                if global_idx < target_rays:
                    for k in range(d_flat):
                        rays[global_idx, k] = pos[k]
                    ray_count += 1
    return rays


class RayCastingSamplingMethod:
    """
    Harvests primitive integer directions of a conditioned cone: guide directions from a seeded serial walk
    started at the Chebyshev center, then the parallel raycast kernel along each of them.
    """
    def __init__(self, Z_reduced: np.ndarray, B_reduced: np.ndarray, d_orig: int, guidance_method: str = 'mcmc', rng_seed: int = -1):
        """
        :param Z_reduced: The sample space basis matrix
        :param B_reduced: The sample bound matrix
        :param d_orig: The original dimensions of the sample space (before reduction)
        :param guidance_method: The ray guidance method to use (``'mcmc'`` or ``'mhs'``).
        :param rng_seed: seed for the (serial) guide-ray walk kernel; ``< 0`` disables
            seeding (nondeterministic).
        :raises ValueError: If ``guidance_method`` is unknown.
        """
        self.Z = np.array(Z_reduced, dtype=np.int64)
        self.B = np.array(B_reduced, dtype=np.float64)
        self.d_orig = d_orig
        self.d_flat = self.Z.shape[1]
        self.rng_seed = int(rng_seed)

        if guidance_method == 'mcmc':
            self.guidance_method = _guide_rays_mcmc
        elif guidance_method == 'mhs':
            self.guidance_method = _guide_rays_mhs
        else:
            raise ValueError('Unknown guidance method')

    def _get_chebyshev_center(self):
        """
        Compute the Chebyshev center of the cone cut by the box ``[-1, 1]^d``: the point maximising the inscribed
        radius ``r`` with ``B_i x + ||B_i|| r <= -1e-5``.
        :return: The center, or ``None`` when the LP fails or ``r <= 1e-9`` (closed cone; also when ``B`` has no
            rows, as the LP is then unbounded).
        """
        m, d = self.B.shape
        c = np.zeros(d + 1)
        c[-1] = -1.0

        A_ub = np.zeros((m, d + 1))
        A_ub[:, :-1] = self.B
        A_ub[:, -1] = np.linalg.norm(self.B, axis=1)

        b_ub = np.full(m, -1e-5)
        bounds = [(-1.0, 1.0) for _ in range(d)] + [(0, None)]

        res = opt.linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
        if res.success and res.x[-1] > 1e-9:
            return res.x[:-1]
        return None

    def _generate_continuous_guide_rays(self, target_rays: int, mix_steps: int = 200):
        """
        Generates continuous guide rays with the configured (serial, seeded) numba walk.
        :param target_rays: Number of guide rays.
        :param mix_steps: Walk steps between recorded rays.
        :return: ``(target_rays, d_flat)`` unit directions, or ``None`` when no Chebyshev center exists.
        """
        start_pos = self._get_chebyshev_center()
        if start_pos is None:
            return None

        # Execute the Numba kernel (serial + seeded for reproducibility)
        rays = self.guidance_method(
            self.d_flat, self.B, start_pos, target_rays, mix_steps, self.rng_seed
        )
        return rays

    def harvest(self, target_rays: int, R_max: float, max_per_ray: int = 1) -> np.ndarray:
        """
        Harvest primitive directions along ``target_rays`` guide rays.
        :param target_rays: Number of guide rays to shoot.
        :param R_max: Radius of the ball the rays are walked to.
        :param max_per_ray: Maximum points recorded per ray.
        :return: The distinct primitive directions (``(n, d_orig)``; an empty array when ``d_flat == 0`` or no
            Chebyshev center exists).
        """
        if self.d_flat == 0:
            return np.array([])

        guide_rays = self._generate_continuous_guide_rays(target_rays)
        if guide_rays is None:
            Logger("XXX Closed Cone.", Logger.Levels.debug).log()
            return np.array([])

        start_t = time.time()
        raw_buffer, counts = _raycast(
            self.d_orig, self.d_flat, self.Z, self.B, guide_rays, R_max, max_per_ray=max_per_ray
        )

        valid_blocks = [raw_buffer[i * max_per_ray: i * max_per_ray + counts[i]]
                        for i in range(len(counts)) if counts[i] > 0]

        if not valid_blocks:
            return np.empty((0, self.d_orig))

        merged = np.vstack(valid_blocks)
        unique_rays = np.unique(merged, axis=0)
        return unique_rays
