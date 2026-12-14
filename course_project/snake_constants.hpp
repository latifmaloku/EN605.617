#pragma once

namespace SnakeConstants
{
    inline constexpr double DEFAULT_ALPHA = 0.69;
    inline constexpr double DEFAULT_BETA = 2.12;
    inline constexpr double DEFAULT_GAMMA = 5;
    inline constexpr int DEFAULT_MAX_ITERATIONS = 20000;
    inline constexpr int RUN_MAX_ITERATIONS = 20000;

    inline constexpr int WINDOW_RADIUS = 2;
    inline constexpr int WINDOW_DIM = 2 * WINDOW_RADIUS + 1;
    inline constexpr int WINDOW_SIZE = WINDOW_DIM * WINDOW_DIM;

    inline constexpr int GAUSSIAN_RADIUS = 5;
    inline constexpr int GAUSSIAN_SIZE = 2 * GAUSSIAN_RADIUS + 1;

    inline constexpr int WINDOW_RADIUS_MIN = 1;
    inline constexpr int WINDOW_RADIUS_MAX = 3;

    inline constexpr int CUDA_IMAGE_BLOCK_DIM_X = 16;
    inline constexpr int CUDA_IMAGE_BLOCK_DIM_Y = 16;
    inline constexpr int CUDA_THREADS_PER_BLOCK = 256;
    inline constexpr int CUDA_WARP_SIZE = 32;
    inline constexpr unsigned int CUDA_FULL_WARP_MASK = 0xffffffffu;
    inline constexpr int CUDA_MAX_WARPS_PER_BLOCK =
        CUDA_THREADS_PER_BLOCK / CUDA_WARP_SIZE;
    inline constexpr int CUDA_MAX_GRADIENT_REDUCTION_BLOCKS = 1024;
    inline constexpr int CUDA_MAX_MOVEMENT_REDUCTION_BLOCKS = 1024;
    inline constexpr int CUDA_MULTI_BLOCK_MOVEMENT_THRESHOLD = 4096;
    inline constexpr int CUDA_MAX_UPDATE_CANDIDATES =
        (2 * WINDOW_RADIUS_MAX + 1) * (2 * WINDOW_RADIUS_MAX + 1);
    constexpr int cudaNextPowerOfTwo(int value)
    {
        int size = 1;
        while (size < value)
            size *= 2;
        return size;
    }
    inline constexpr int CUDA_MAX_UPDATE_THREADS_PER_POINT =
        cudaNextPowerOfTwo(CUDA_MAX_UPDATE_CANDIDATES);
    inline constexpr int CUDA_MAX_UPDATE_WARPS =
        (CUDA_MAX_UPDATE_THREADS_PER_POINT + CUDA_WARP_SIZE - 1) /
        CUDA_WARP_SIZE;

    inline constexpr int RESAMPLE_INTERVAL = 20;
    inline constexpr int RESAMPLE_POINT_THRESHOLD = 15;
    inline constexpr int CONVERGENCE_STABLE_CHECKS = 3;
    inline constexpr float CONVERGENCE_MEAN_MOVEMENT_THRESHOLD = 0.026000001f;
    inline constexpr float CONVERGENCE_MAX_MOVEMENT_THRESHOLD = 0.2f;
    inline constexpr int MIN_CONTOUR_POINTS = 3;
    inline constexpr float INITIAL_RESAMPLE_SPACING = 1.5f;
    inline constexpr float RESAMPLE_SPACING = 4.0f;
    inline constexpr float BALLOON_WEIGHT = 0.15f;
    inline constexpr float GAUSSIAN_SIGMA = 1.0f;

    inline constexpr float GEOMETRY_EPSILON = 1e-4f;
    inline constexpr float ENERGY_EPSILON = 1e-6f;

    static_assert(CUDA_WARP_SIZE == 32,
                  "CUDA hardware warp size is fixed at 32 threads.");
    static_assert(CUDA_THREADS_PER_BLOCK >= CUDA_WARP_SIZE &&
                      CUDA_THREADS_PER_BLOCK <= 1024 &&
                      CUDA_THREADS_PER_BLOCK % CUDA_WARP_SIZE == 0,
                  "CUDA_THREADS_PER_BLOCK must be a warp multiple up to 1024.");
    static_assert(CUDA_IMAGE_BLOCK_DIM_X * CUDA_IMAGE_BLOCK_DIM_Y <= 1024,
                  "CUDA image block dimensions exceed the CUDA thread limit.");
    static_assert(CUDA_MAX_UPDATE_THREADS_PER_POINT <= 1024,
                  "CUDA update block exceeds the CUDA thread limit.");
}
