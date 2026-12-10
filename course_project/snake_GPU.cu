#include "snake_GPU.hpp"
#include "snake_constants.hpp"
#include "fft_sharpening.cuh"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <cuda_runtime.h>
#include <chrono>
#include <cfloat>
#include <iomanip>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace
{
    using namespace SnakeConstants;
    constexpr int IMAGE_TILE_DIM = 16;
    constexpr int REDUCTION_BLOCK_SIZE = 256;
    constexpr int MAX_GRADIENT_REDUCTION_BLOCKS = 1024;
    constexpr int MAX_MOVEMENT_REDUCTION_BLOCKS = 1024;
    constexpr int MULTI_BLOCK_MOVEMENT_THRESHOLD = 4096;
    constexpr int CONVERGENCE_POLL_INTERVAL = 16;

    struct MovementConvergenceState
    {
        float meanMovement;
        float maxMovement;
        int stableChecks;
        int converged;
        int convergenceIteration;
    };

    struct DeviceFloatBuffer
    {
        float *data = nullptr;

        ~DeviceFloatBuffer()
        {
            if (data)
                cudaFree(data);
        }
    };

    // Gaussian kernel weights for separable convolution.
    __constant__ float d_gaussian[GAUSSIAN_SIZE];

    // Reports CUDA errors and exits when a GPU operation fails.
    void checkCuda(cudaError_t result, const char *msg)
    {
        if (result != cudaSuccess)
        {
            std::cerr << "CUDA Error (" << msg << "): " << cudaGetErrorString(result) << "\n";
            std::exit(EXIT_FAILURE);
        }
    }

    // Clamps a value to the range [low, high] on the device.
    __device__ inline int clampDevice(int value, int low, int high)
    {
        return max(low, min(value, high));
    }

    // Applies the horizontal pass of the separable Gaussian blur.
    __global__ void gaussianHorizontalKernel(const unsigned char *src,
                                             float *dst, int cols, int rows)
    {
        __shared__ unsigned char tile
            [IMAGE_TILE_DIM][IMAGE_TILE_DIM + 2 * GAUSSIAN_RADIUS];
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        const int tileStartX = blockIdx.x * blockDim.x;

        for (int tileX = threadIdx.x;
             tileX < blockDim.x + 2 * GAUSSIAN_RADIUS;
             tileX += blockDim.x)
        {
            const int sourceX = clampDevice(
                tileStartX + tileX - GAUSSIAN_RADIUS, 0, cols - 1);
            tile[threadIdx.y][tileX] =
                y < rows ? src[y * cols + sourceX] : 0;
        }
        __syncthreads();
        if (x >= cols || y >= rows)
            return;

        float sum = 0.0f;
        for (int k = -GAUSSIAN_RADIUS; k <= GAUSSIAN_RADIUS; ++k)
        {
            sum += d_gaussian[k + GAUSSIAN_RADIUS] *
                   tile[threadIdx.y][threadIdx.x + k + GAUSSIAN_RADIUS];
        }
        dst[y * cols + x] = sum;
    }

    // Applies the vertical pass of the separable Gaussian blur.
    __global__ void gaussianVerticalKernel(const float *src,
                                           float *dst, int cols, int rows)
    {
        __shared__ float tile
            [IMAGE_TILE_DIM + 2 * GAUSSIAN_RADIUS][IMAGE_TILE_DIM];
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        const int tileStartY = blockIdx.y * blockDim.y;

        for (int tileY = threadIdx.y;
             tileY < blockDim.y + 2 * GAUSSIAN_RADIUS;
             tileY += blockDim.y)
        {
            const int sourceY = clampDevice(
                tileStartY + tileY - GAUSSIAN_RADIUS, 0, rows - 1);
            tile[tileY][threadIdx.x] =
                x < cols ? src[sourceY * cols + x] : 0.0f;
        }
        __syncthreads();
        if (x >= cols || y >= rows)
            return;

        float sum = 0.0f;
        for (int k = -GAUSSIAN_RADIUS; k <= GAUSSIAN_RADIUS; ++k)
        {
            sum += d_gaussian[k + GAUSSIAN_RADIUS] *
                   tile[threadIdx.y + k + GAUSSIAN_RADIUS][threadIdx.x];
        }
        dst[y * cols + x] = sum;
    }

    // Computes the Sobel gradient magnitude from the blurred image.
    __global__ void sobelMagnitudeKernel(const float *blurred, float *magnitude,
                                         int cols, int rows)
    {
        __shared__ float tile[IMAGE_TILE_DIM + 2][IMAGE_TILE_DIM + 2];
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        const int tileThread = threadIdx.y * blockDim.x + threadIdx.x;
        const int tileElements = (blockDim.x + 2) * (blockDim.y + 2);
        for (int index = tileThread; index < tileElements;
             index += blockDim.x * blockDim.y)
        {
            const int tileX = index % (blockDim.x + 2);
            const int tileY = index / (blockDim.x + 2);
            const int sourceX = clampDevice(
                blockIdx.x * blockDim.x + tileX - 1, 0, cols - 1);
            const int sourceY = clampDevice(
                blockIdx.y * blockDim.y + tileY - 1, 0, rows - 1);
            tile[tileY][tileX] = blurred[sourceY * cols + sourceX];
        }
        __syncthreads();
        if (x >= cols || y >= rows)
            return;

        const int tileX = threadIdx.x + 1;
        const int tileY = threadIdx.y + 1;
        const float a = tile[tileY - 1][tileX - 1];
        const float b = tile[tileY - 1][tileX];
        const float c = tile[tileY - 1][tileX + 1];
        const float d = tile[tileY][tileX - 1];
        const float f = tile[tileY][tileX + 1];
        const float g = tile[tileY + 1][tileX - 1];
        const float h = tile[tileY + 1][tileX];
        const float j = tile[tileY + 1][tileX + 1];

        const float gx = -a + c - 2.0f * d + 2.0f * f - g + j;
        const float gy = -a - 2.0f * b - c + g + 2.0f * h + j;
        magnitude[y * cols + x] = hypotf(gx, gy);
    }

    __global__ void reduceGradientMaxKernel(const float *gradient,
                                            float *partialMax, int count)
    {
        __shared__ float blockMax[REDUCTION_BLOCK_SIZE];
        const int tid = threadIdx.x;
        float maxValue = 0.0f;
        for (int i = blockIdx.x * blockDim.x + tid; i < count;
             i += gridDim.x * blockDim.x)
        {
            maxValue = fmaxf(maxValue, gradient[i]);
        }
        blockMax[tid] = maxValue;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                blockMax[tid] = fmaxf(blockMax[tid], blockMax[tid + stride]);
            __syncthreads();
        }
        if (tid == 0)
            partialMax[blockIdx.x] = blockMax[0];
    }

    __global__ void reducePartialMaxKernel(const float *partialMax,
                                           int partialCount, float *maxValue)
    {
        __shared__ float blockMax[REDUCTION_BLOCK_SIZE];
        const int tid = threadIdx.x;
        float localMax = 0.0f;
        for (int i = tid; i < partialCount; i += blockDim.x)
            localMax = fmaxf(localMax, partialMax[i]);
        blockMax[tid] = localMax;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                blockMax[tid] = fmaxf(blockMax[tid], blockMax[tid + stride]);
            __syncthreads();
        }
        if (tid == 0)
            *maxValue = blockMax[0];
    }

    // Normalizes the gradient magnitude to the range [0, 1].
    __global__ void normalizeGradientKernel(float *gradient, int count,
                                            const float *maxValue)
    {
        __shared__ float blockMaximum;
        if (threadIdx.x == 0)
            blockMaximum = *maxValue;
        __syncthreads();

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < count)
        {
            gradient[idx] = (blockMaximum > ENERGY_EPSILON)
                                ? gradient[idx] / blockMaximum
                                : 0.0f;
        }
    }

    // Computes the gradient magnitude of the input image on the GPU.
    float *computeGradientMagnitudeGPU(const cv::Mat &gray,
                                       const float *weights)
    {
        const int cols = gray.cols;
        const int rows = gray.rows;
        const int count = cols * rows;
        const size_t imageBytes = static_cast<size_t>(count) * sizeof(unsigned char);
        const size_t floatBytes = static_cast<size_t>(count) * sizeof(float);

        unsigned char *d_workspace = nullptr;
        float *d_gradient = nullptr;

        const size_t floatOffset =
            ((imageBytes + alignof(float) - 1) / alignof(float)) *
            alignof(float);
        const int partialCount = std::min(
            (count - 1) / REDUCTION_BLOCK_SIZE + 1,
            MAX_GRADIENT_REDUCTION_BLOCKS);
        const size_t workspaceBytes =
            floatOffset +
            (2 * static_cast<size_t>(count) + partialCount + 1) *
                sizeof(float);
        unsigned char *d_gray = nullptr;
        checkCuda(cudaMalloc(&d_workspace, workspaceBytes),
                  "cudaMalloc gradient workspace");
        d_gray = d_workspace;
        float *d_blurTemp =
            reinterpret_cast<float *>(d_workspace + floatOffset);
        float *d_blurred = d_blurTemp + count;
        float *d_partialMax = d_blurred + count;
        float *d_maxValue = d_partialMax + partialCount;
        checkCuda(cudaMalloc(&d_gradient, floatBytes), "cudaMalloc d_gradient");
        checkCuda(cudaMemcpy(d_gray, gray.data, imageBytes, cudaMemcpyHostToDevice),
                  "copy grayscale image to GPU");

        checkCuda(cudaMemcpyToSymbol(d_gaussian, weights,
                                     GAUSSIAN_SIZE * sizeof(float)),
                  "copy Gaussian weights");

        const dim3 block(IMAGE_TILE_DIM, IMAGE_TILE_DIM);
        const dim3 grid((cols + block.x - 1) / block.x,
                        (rows + block.y - 1) / block.y);
        gaussianHorizontalKernel<<<grid, block>>>(d_gray, d_blurTemp, cols, rows);
        checkCuda(cudaGetLastError(), "gaussianHorizontalKernel launch");
        gaussianVerticalKernel<<<grid, block>>>(d_blurTemp, d_blurred, cols, rows);
        checkCuda(cudaGetLastError(), "gaussianVerticalKernel launch");
        sobelMagnitudeKernel<<<grid, block>>>(d_blurred, d_gradient, cols, rows);
        checkCuda(cudaGetLastError(), "sobelMagnitudeKernel launch");

        reduceGradientMaxKernel<<<partialCount, REDUCTION_BLOCK_SIZE>>>(
            d_gradient, d_partialMax, count);
        checkCuda(cudaGetLastError(), "reduceGradientMaxKernel launch");
        reducePartialMaxKernel<<<1, REDUCTION_BLOCK_SIZE>>>(
            d_partialMax, partialCount, d_maxValue);
        checkCuda(cudaGetLastError(), "reducePartialMaxKernel launch");
        normalizeGradientKernel<<<(count - 1) / REDUCTION_BLOCK_SIZE + 1,
                                  REDUCTION_BLOCK_SIZE>>>(
            d_gradient, count, d_maxValue);
        checkCuda(cudaGetLastError(), "normalizeGradientKernel launch");

        checkCuda(cudaFree(d_workspace), "cudaFree gradient workspace");
        return d_gradient;
    }

    __device__ inline void updateConvergenceState(
        MovementConvergenceState *state, float movementSum,
        float movementMax, int count, float meanThreshold,
        float maxThreshold, int stableChecksRequired, int resampled,
        int iteration)
    {
        state->meanMovement = movementSum / count;
        state->maxMovement = movementMax;
        if (resampled)
            state->stableChecks = 0;

        const bool movementStable =
            state->meanMovement <= meanThreshold &&
            state->maxMovement <= maxThreshold;
        state->stableChecks =
            movementStable ? state->stableChecks + 1 : 0;
        if (state->stableChecks >= stableChecksRequired)
        {
            state->converged = 1;
            state->convergenceIteration = iteration;
        }
    }

    // Computes the centroid using one cooperative block.
    __global__ void computeCentroidKernel(
        const float2 *points, int n, float2 *centroid,
        const MovementConvergenceState *convergenceState)
    {
        if (convergenceState->converged)
            return;

        __shared__ float warpSumX[8];
        __shared__ float warpSumY[8];

        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const unsigned int mask = __activemask();
        float sumX = 0.0f;
        float sumY = 0.0f;
        for (int i = tid; i < n; i += blockDim.x)
        {
            sumX += points[i].x;
            sumY += points[i].y;
        }

        for (int offset = 16; offset > 0; offset >>= 1)
        {
            sumX += __shfl_down_sync(mask, sumX, offset);
            sumY += __shfl_down_sync(mask, sumY, offset);
        }
        if (lane == 0)
        {
            warpSumX[warp] = sumX;
            warpSumY[warp] = sumY;
        }
        __syncthreads();

        if (warp == 0)
        {
            sumX = lane < 8 ? warpSumX[lane] : 0.0f;
            sumY = lane < 8 ? warpSumY[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                sumX += __shfl_down_sync(mask, sumX, offset);
                sumY += __shfl_down_sync(mask, sumY, offset);
            }
            if (lane == 0)
            {
                centroid->x = sumX / n;
                centroid->y = sumY / n;
            }
        }
    }

    // Evaluates candidate energies with warp reductions and one block per point.
    __global__ void updateSnakeKernel(
        const float2 *pointsIn, float2 *pointsOut, const float *gradMag,
        const float2 *centroid, int n, int cols, int rows, float alpha,
        float beta, float gamma, float balloonWeight, int windowRadius,
        int windowSize, float *pointMovement,
        const MovementConvergenceState *convergenceState)
    {
        const int i = blockIdx.x;
        const int tid = threadIdx.x;
        if (convergenceState->converged)
        {
            if (tid == 0)
            {
                pointsOut[i] = pointsIn[i];
                pointMovement[i] = 0.0f;
            }
            return;
        }

        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int warpCount = (blockDim.x + 31) >> 5;
        const unsigned int mask = __activemask();
        const int windowDim = 2 * windowRadius + 1;

        __shared__ float2 sharedPrev;
        __shared__ float2 sharedCurr;
        __shared__ float2 sharedNext;
        __shared__ float sharedNormalX;
        __shared__ float sharedNormalY;
        __shared__ int sharedBaseX;
        __shared__ int sharedBaseY;
        __shared__ float warpMaxCont[2];
        __shared__ float warpMaxCurv[2];
        __shared__ float warpBestEnergy[2];
        __shared__ int warpBestIndex[2];

        if (tid == 0)
        {
            const int prev = (i - 1 + n) % n;
            const int next = (i + 1) % n;
            sharedPrev = pointsIn[prev];
            sharedCurr = pointsIn[i];
            sharedNext = pointsIn[next];
            sharedBaseX = __float2int_rn(sharedCurr.x);
            sharedBaseY = __float2int_rn(sharedCurr.y);

            const float tx = sharedNext.x - sharedPrev.x;
            const float ty = sharedNext.y - sharedPrev.y;
            const float tangentLength = hypotf(tx, ty);
            sharedNormalX = 0.0f;
            sharedNormalY = 0.0f;
            if (tangentLength > ENERGY_EPSILON)
            {
                sharedNormalX = -ty / tangentLength;
                sharedNormalY = tx / tangentLength;
                const float toCenterX = centroid->x - sharedCurr.x;
                const float toCenterY = centroid->y - sharedCurr.y;
                if (sharedNormalX * toCenterX + sharedNormalY * toCenterY < 0.0f)
                {
                    sharedNormalX = -sharedNormalX;
                    sharedNormalY = -sharedNormalY;
                }
            }
        }
        __syncthreads();

        float cont = 0.0f;
        float curv = 0.0f;
        float eBalloon = 0.0f;
        float eImg = 0.0f;
        if (tid < windowSize)
        {
            const int dy = (tid / windowDim) - windowRadius;
            const int dx = (tid % windowDim) - windowRadius;
            const float candidateX = static_cast<float>(
                clampDevice(sharedBaseX + dx, 1, cols - 2));
            const float candidateY = static_cast<float>(
                clampDevice(sharedBaseY + dy, 1, rows - 2));

            const float distPrevX = candidateX - sharedPrev.x;
            const float distPrevY = candidateY - sharedPrev.y;
            const float distNextX = sharedNext.x - candidateX;
            const float distNextY = sharedNext.y - candidateY;
            cont = distPrevX * distPrevX + distPrevY * distPrevY +
                   distNextX * distNextX + distNextY * distNextY;

            const float d2x = sharedPrev.x - 2.0f * candidateX + sharedNext.x;
            const float d2y = sharedPrev.y - 2.0f * candidateY + sharedNext.y;
            curv = d2x * d2x + d2y * d2y;

            const float moveX = candidateX - sharedCurr.x;
            const float moveY = candidateY - sharedCurr.y;
            eBalloon = -(moveX * sharedNormalX + moveY * sharedNormalY) /
                       windowRadius;
            const int pixelX =
                clampDevice(__float2int_rn(candidateX), 1, cols - 2);
            const int pixelY =
                clampDevice(__float2int_rn(candidateY), 1, rows - 2);
            eImg = -gradMag[pixelY * cols + pixelX];
        }

        float maxCont = cont;
        float maxCurv = curv;
        const int warpWidth = blockDim.x < 32 ? blockDim.x : 32;
        for (int offset = warpWidth / 2; offset > 0; offset >>= 1)
        {
            maxCont = fmaxf(maxCont,
                            __shfl_down_sync(mask, maxCont, offset));
            maxCurv = fmaxf(maxCurv,
                            __shfl_down_sync(mask, maxCurv, offset));
        }

        if (warpCount > 1)
        {
            if (lane == 0)
            {
                warpMaxCont[warp] = maxCont;
                warpMaxCurv[warp] = maxCurv;
            }
            __syncthreads();
            float blockMaxCont = 0.0f;
            float blockMaxCurv = 0.0f;
            if (lane == 0)
            {
                blockMaxCont = fmaxf(warpMaxCont[0], warpMaxCont[1]);
                blockMaxCurv = fmaxf(warpMaxCurv[0], warpMaxCurv[1]);
            }
            maxCont = __shfl_sync(mask, blockMaxCont, 0);
            maxCurv = __shfl_sync(mask, blockMaxCurv, 0);
        }
        else
        {
            maxCont = __shfl_sync(mask, maxCont, 0);
            maxCurv = __shfl_sync(mask, maxCurv, 0);
        }

        float energy = FLT_MAX;
        if (tid < windowSize)
        {
            energy = alpha * (cont / fmaxf(ENERGY_EPSILON, maxCont)) +
                     beta * (curv / fmaxf(ENERGY_EPSILON, maxCurv)) +
                     balloonWeight * eBalloon + gamma * eImg;
        }
        int bestIndex = tid;
        float bestEnergy = energy;
        for (int offset = warpWidth / 2; offset > 0; offset >>= 1)
        {
            const float otherEnergy =
                __shfl_down_sync(mask, bestEnergy, offset);
            const int otherIndex = __shfl_down_sync(mask, bestIndex, offset);
            if (otherEnergy < bestEnergy ||
                (otherEnergy == bestEnergy && otherIndex < bestIndex))
            {
                bestEnergy = otherEnergy;
                bestIndex = otherIndex;
            }
        }

        if (warpCount > 1)
        {
            if (lane == 0)
            {
                warpBestEnergy[warp] = bestEnergy;
                warpBestIndex[warp] = bestIndex;
            }
            __syncthreads();
            float blockBestEnergy = FLT_MAX;
            int blockBestIndex = windowSize;
            if (lane == 0)
            {
                for (int w = 0; w < warpCount; ++w)
                {
                    if (warpBestEnergy[w] < blockBestEnergy ||
                        (warpBestEnergy[w] == blockBestEnergy &&
                         warpBestIndex[w] < blockBestIndex))
                    {
                        blockBestEnergy = warpBestEnergy[w];
                        blockBestIndex = warpBestIndex[w];
                    }
                }
            }
            bestIndex = __shfl_sync(mask, blockBestIndex, 0);
        }
        else
        {
            bestIndex = __shfl_sync(mask, bestIndex, 0);
        }

        if (tid == 0)
        {
            const int bestDy = (bestIndex / windowDim) - windowRadius;
            const int bestDx = (bestIndex % windowDim) - windowRadius;
            const float2 bestPoint = make_float2(
                static_cast<float>(
                    clampDevice(sharedBaseX + bestDx, 1, cols - 2)),
                static_cast<float>(
                    clampDevice(sharedBaseY + bestDy, 1, rows - 2)));
            pointsOut[i] = bestPoint;
            const int movementX =
                __float2int_rn(bestPoint.x) - __float2int_rn(sharedCurr.x);
            const int movementY =
                __float2int_rn(bestPoint.y) - __float2int_rn(sharedCurr.y);
            pointMovement[i] =
                hypotf(static_cast<float>(movementX),
                       static_cast<float>(movementY));
        }
    }

    __global__ void reducePointMovementKernel(
        const float *pointMovement, int count,
        MovementConvergenceState *convergenceState,
        float meanThreshold, float maxThreshold, int stableChecksRequired,
        int resampled, int iteration)
    {
        __shared__ float warpSums[REDUCTION_BLOCK_SIZE / 32];
        __shared__ float warpMaxima[REDUCTION_BLOCK_SIZE / 32];
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (convergenceState->converged)
            return;

        float movementSum = 0.0f;
        float movementMax = 0.0f;
        for (int i = tid; i < count; i += blockDim.x)
        {
            const float movement = pointMovement[i];
            movementSum += movement;
            movementMax = fmaxf(movementMax, movement);
        }

        const unsigned int mask = 0xffffffffu;
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            movementSum += __shfl_down_sync(mask, movementSum, offset);
            movementMax = fmaxf(
                movementMax, __shfl_down_sync(mask, movementMax, offset));
        }
        if (lane == 0)
        {
            warpSums[warp] = movementSum;
            warpMaxima[warp] = movementMax;
        }
        __syncthreads();

        if (warp == 0)
        {
            movementSum = lane < REDUCTION_BLOCK_SIZE / 32
                              ? warpSums[lane]
                              : 0.0f;
            movementMax = lane < REDUCTION_BLOCK_SIZE / 32
                              ? warpMaxima[lane]
                              : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                movementSum += __shfl_down_sync(mask, movementSum, offset);
                movementMax = fmaxf(
                    movementMax, __shfl_down_sync(mask, movementMax, offset));
            }
            if (lane == 0)
            {
                updateConvergenceState(
                    convergenceState, movementSum, movementMax, count,
                    meanThreshold, maxThreshold, stableChecksRequired,
                    resampled, iteration);
            }
        }
    }

    __global__ void reducePointMovementPartialsKernel(
        const float *pointMovement, int count, float2 *partials,
        const MovementConvergenceState *convergenceState)
    {
        if (convergenceState->converged)
            return;

        __shared__ float warpSums[REDUCTION_BLOCK_SIZE / 32];
        __shared__ float warpMaxima[REDUCTION_BLOCK_SIZE / 32];
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float movementSum = 0.0f;
        float movementMax = 0.0f;
        for (int i = blockIdx.x * blockDim.x + tid; i < count;
             i += gridDim.x * blockDim.x)
        {
            const float movement = pointMovement[i];
            movementSum += movement;
            movementMax = fmaxf(movementMax, movement);
        }

        const unsigned int mask = 0xffffffffu;
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            movementSum += __shfl_down_sync(mask, movementSum, offset);
            movementMax = fmaxf(
                movementMax, __shfl_down_sync(mask, movementMax, offset));
        }
        if (lane == 0)
        {
            warpSums[warp] = movementSum;
            warpMaxima[warp] = movementMax;
        }
        __syncthreads();

        if (warp == 0)
        {
            movementSum = lane < REDUCTION_BLOCK_SIZE / 32
                              ? warpSums[lane]
                              : 0.0f;
            movementMax = lane < REDUCTION_BLOCK_SIZE / 32
                              ? warpMaxima[lane]
                              : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                movementSum += __shfl_down_sync(mask, movementSum, offset);
                movementMax = fmaxf(
                    movementMax, __shfl_down_sync(mask, movementMax, offset));
            }
            if (lane == 0)
                partials[blockIdx.x] = make_float2(movementSum, movementMax);
        }
    }

    __global__ void finalizePointMovementPartialsKernel(
        const float2 *partials, int partialCount, int count,
        MovementConvergenceState *convergenceState,
        float meanThreshold, float maxThreshold, int stableChecksRequired,
        int resampled, int iteration)
    {
        __shared__ float warpSums[REDUCTION_BLOCK_SIZE / 32];
        __shared__ float warpMaxima[REDUCTION_BLOCK_SIZE / 32];
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (convergenceState->converged)
            return;

        float movementSum = 0.0f;
        float movementMax = 0.0f;
        for (int i = tid; i < partialCount; i += blockDim.x)
        {
            movementSum += partials[i].x;
            movementMax = fmaxf(movementMax, partials[i].y);
        }

        const unsigned int mask = 0xffffffffu;
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            movementSum += __shfl_down_sync(mask, movementSum, offset);
            movementMax = fmaxf(
                movementMax, __shfl_down_sync(mask, movementMax, offset));
        }
        if (lane == 0)
        {
            warpSums[warp] = movementSum;
            warpMaxima[warp] = movementMax;
        }
        __syncthreads();

        if (warp == 0)
        {
            movementSum = lane < REDUCTION_BLOCK_SIZE / 32
                              ? warpSums[lane]
                              : 0.0f;
            movementMax = lane < REDUCTION_BLOCK_SIZE / 32
                              ? warpMaxima[lane]
                              : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                movementSum += __shfl_down_sync(mask, movementSum, offset);
                movementMax = fmaxf(
                    movementMax, __shfl_down_sync(mask, movementMax, offset));
            }
            if (lane == 0)
            {
                updateConvergenceState(
                    convergenceState, movementSum, movementMax, count,
                    meanThreshold, maxThreshold, stableChecksRequired,
                    resampled, iteration);
            }
        }
    }

}

Snake_GPU::Snake_GPU(double alpha, double beta, double gamma,
                     double balloonWeight, int windowRadius,
                     int resampleInterval, float resampleSpacing,
                     float initialResampleSpacing, float gaussianSigma)
    : Snake_Base(alpha, beta, gamma, balloonWeight, windowRadius,
                 resampleInterval, resampleSpacing,
                 initialResampleSpacing, gaussianSigma) {}

cv::Mat Snake_GPU::sharpenImageFFT(const cv::Mat &image,
                                   float frequencySigma,
                                   float sharpenStrength)
{
    if (image.empty())
    {
        throw std::invalid_argument("FFT sharpening requires a non-empty image.");
    }
    if (image.channels() != 1 && image.channels() != 3 &&
        image.channels() != 4)
    {
        throw std::invalid_argument(
            "FFT sharpening requires an image with 1, 3, or 4 channels.");
    }

    const cv::Mat gray = convertToGray8(image);

    cv::Mat inputFloat;
    gray.convertTo(inputFloat, CV_32F);
    if (!inputFloat.isContinuous())
    {
        inputFloat = inputFloat.clone();
    }

    const int width = inputFloat.cols;
    const int height = inputFloat.rows;
    const size_t pixelCount = inputFloat.total();
    const size_t imageBytes = pixelCount * sizeof(float);
    DeviceFloatBuffer deviceInput;
    DeviceFloatBuffer deviceOutput;
    checkCuda(cudaMalloc(&deviceInput.data, imageBytes),
              "allocate FFT input");
    checkCuda(cudaMalloc(&deviceOutput.data, imageBytes),
              "allocate FFT output");
    checkCuda(cudaMemcpy(deviceInput.data, inputFloat.ptr<float>(),
                         imageBytes, cudaMemcpyHostToDevice),
              "copy FFT input image");

    if (!FFTSharpening::execute(deviceInput.data, deviceOutput.data,
                                width, height, frequencySigma,
                                sharpenStrength))
    {
        throw std::runtime_error("GPU FFT image sharpening failed.");
    }

    cv::Mat outputFloat(height, width, CV_32F);
    checkCuda(cudaMemcpy(outputFloat.ptr<float>(), deviceOutput.data,
                         imageBytes, cudaMemcpyDeviceToHost),
              "copy sharpened FFT image");

    cv::Mat sharpened;
    outputFloat.convertTo(sharpened, CV_8U,
                          1.0 / static_cast<double>(pixelCount));
    cv::Mat colorSharpened;
    cv::cvtColor(sharpened, colorSharpened, cv::COLOR_GRAY2BGR);
    return colorSharpened;
}

void Snake_GPU::run(int maxIterations, float meanMovementThreshold,
                    float maxMovementThreshold, int stableChecksRequired)
{
    if (!canRun(maxIterations, "Snake_GPU", meanMovementThreshold,
                maxMovementThreshold, stableChecksRequired))
    {
        return;
    }

    // Start timing the setup phase.
    const auto setupStart = std::chrono::high_resolution_clock::now();

    const int cols = m_image.cols;
    const int rows = m_image.rows;

    // Use the shared image conversion and Gaussian weights for CPU/GPU parity.
    const cv::Mat gray = convertToGray8(m_image);
    float gaussianWeights[SnakeConstants::GAUSSIAN_SIZE];
    buildGaussianKernel(m_gaussianSigma, gaussianWeights);
    float *d_gradMag = computeGradientMagnitudeGPU(gray, gaussianWeights);

    // Allocate GPU buffers for the contour and evolution state.
    float2 *d_pointsA = nullptr;
    float2 *d_pointsB = nullptr;
    float2 *d_centroid = nullptr;
    float *d_pointMovement = nullptr;
    float2 *d_movementPartials = nullptr;
    MovementConvergenceState *d_convergenceState = nullptr;

    int count = static_cast<int>(m_snakePoints.size());
    int capacity = std::max(count * 2, 2048);
    int movementCapacity = capacity;
    checkCuda(cudaMalloc(&d_pointsA, capacity * sizeof(float2)), "cudaMalloc d_pointsA");
    checkCuda(cudaMalloc(&d_pointsB, capacity * sizeof(float2)), "cudaMalloc d_pointsB");
    checkCuda(cudaMalloc(&d_centroid, sizeof(float2)), "cudaMalloc d_centroid");
    checkCuda(cudaMalloc(&d_pointMovement, capacity * sizeof(float)),
              "cudaMalloc d_pointMovement");
    checkCuda(cudaMalloc(&d_movementPartials,
                         MAX_MOVEMENT_REDUCTION_BLOCKS * sizeof(float2)),
              "cudaMalloc d_movementPartials");
    checkCuda(cudaMalloc(&d_convergenceState,
                         sizeof(MovementConvergenceState)),
              "cudaMalloc d_convergenceState");
    checkCuda(cudaMemset(d_convergenceState, 0,
                         sizeof(MovementConvergenceState)),
              "initialize d_convergenceState");

    // Convert the initial snake points to floating-point for GPU evolution.
    const std::vector<cv::Point2f> initialPoints =
        convertToFloatPoints(m_snakePoints);
    std::vector<float2> hostPoints(count);
    for (int i = 0; i < count; ++i)
        hostPoints[i] = make_float2(initialPoints[i].x, initialPoints[i].y);
    checkCuda(cudaMemcpy(d_pointsA, hostPoints.data(), count * sizeof(float2),
                         cudaMemcpyHostToDevice), "copy initial contour to GPU");

    float2 *d_pointsIn = d_pointsA;
    float2 *d_pointsOut = d_pointsB;

    const int windowSize =
        (2 * m_windowRadius + 1) * (2 * m_windowRadius + 1);
    int updateBlockSize = 1;
    while (updateBlockSize < windowSize)
        updateBlockSize *= 2;

    // Warm up the CUDA context and kernels without changing the initial contour.
    computeCentroidKernel<<<1, 256>>>(d_pointsIn, count, d_centroid,
                                      d_convergenceState);
    updateSnakeKernel<<<count, updateBlockSize>>>(
        d_pointsIn, d_pointsOut, d_gradMag, d_centroid,
        count, cols, rows,
        static_cast<float>(m_alpha), static_cast<float>(m_beta),
        static_cast<float>(m_gamma), static_cast<float>(m_balloonWeight),
        m_windowRadius, windowSize, d_pointMovement, d_convergenceState);
    checkCuda(cudaDeviceSynchronize(), "warmup GPU kernels");
    std::swap(d_pointsIn, d_pointsOut);
    std::swap(d_pointsIn, d_pointsOut);

    const auto evolutionStart = std::chrono::high_resolution_clock::now();
    // Main iterative evolution loop. Convergence is tracked on the GPU and
    // polled periodically; updateSnakeKernel copies points through after stopping.
    for (int iter = 0; iter < maxIterations; ++iter)
    {
        bool resampled = false;
        // Resample the contour every RESAMPLE_INTERVAL iterations if it has enough points.
        if (iter > 0 && iter % m_resampleInterval == 0 &&
            count > RESAMPLE_POINT_THRESHOLD)
        {
            hostPoints.resize(count);
            checkCuda(cudaMemcpy(hostPoints.data(), d_pointsIn,
                                 count * sizeof(float2),
                                 cudaMemcpyDeviceToHost),
                      "copy contour for shared resampling");
            std::vector<cv::Point2f> hostContour(count);
            for (int i = 0; i < count; ++i)
                hostContour[i] = cv::Point2f(hostPoints[i].x, hostPoints[i].y);
            const std::vector<cv::Point2f> resampledContour =
                resampleClosedContour(hostContour, m_resampleSpacing);
            const int newCount = static_cast<int>(resampledContour.size());
            std::vector<float2> resampledPoints(newCount);
            for (int i = 0; i < newCount; ++i)
                resampledPoints[i] =
                    make_float2(resampledContour[i].x, resampledContour[i].y);

            if (newCount > capacity)
            {
                const int newCapacity = std::max(newCount, capacity * 2);
                float2 *resizedPointsIn = nullptr;
                float2 *resizedPointsOut = nullptr;
                checkCuda(cudaMalloc(&resizedPointsIn,
                                     newCapacity * sizeof(float2)),
                          "allocate resized input contour");
                checkCuda(cudaMalloc(&resizedPointsOut,
                                     newCapacity * sizeof(float2)),
                          "allocate resized output contour");
                if (newCount > 0)
                {
                    checkCuda(cudaMemcpy(resizedPointsIn, resampledPoints.data(),
                                         newCount * sizeof(float2),
                                         cudaMemcpyHostToDevice),
                              "copy resampled contour to resized buffer");
                }
                checkCuda(cudaFree(d_pointsIn),
                          "free old input contour after resize");
                checkCuda(cudaFree(d_pointsOut),
                          "free old output contour after resize");
                d_pointsIn = resizedPointsIn;
                d_pointsOut = resizedPointsOut;
                capacity = newCapacity;

                if (capacity > movementCapacity)
                {
                    float *resizedMovement = nullptr;
                    checkCuda(cudaMalloc(&resizedMovement,
                                         capacity * sizeof(float)),
                              "allocate resized point movement buffer");
                    checkCuda(cudaFree(d_pointMovement),
                              "free old point movement buffer");
                    d_pointMovement = resizedMovement;
                    movementCapacity = capacity;
                }
            }
            else if (newCount > 0)
            {
                checkCuda(cudaMemcpy(d_pointsOut, resampledPoints.data(),
                                     newCount * sizeof(float2),
                                     cudaMemcpyHostToDevice),
                          "copy resampled contour to GPU");
                std::swap(d_pointsIn, d_pointsOut);
            }

            count = newCount;
            resampled = true;
            if (count < SnakeConstants::MIN_CONTOUR_POINTS)
                break;
        }
        // Compute the centroid of the current contour points.
        computeCentroidKernel<<<1, 256>>>(d_pointsIn, count, d_centroid,
                                          d_convergenceState);
        checkCuda(cudaGetLastError(), "computeCentroidKernel launch");
        // Update the contour points based on energy minimization.
        updateSnakeKernel<<<count, updateBlockSize>>>(
            d_pointsIn, d_pointsOut, d_gradMag, d_centroid,
            count, cols, rows,
            static_cast<float>(m_alpha), static_cast<float>(m_beta),
            static_cast<float>(m_gamma), static_cast<float>(m_balloonWeight),
            m_windowRadius, windowSize, d_pointMovement,
            d_convergenceState);
        checkCuda(cudaGetLastError(), "updateSnakeKernel launch");

        std::swap(d_pointsIn, d_pointsOut);

        if (count > MULTI_BLOCK_MOVEMENT_THRESHOLD)
        {
            const int partialCount = std::min(
                (count - 1) / REDUCTION_BLOCK_SIZE + 1,
                MAX_MOVEMENT_REDUCTION_BLOCKS);
            reducePointMovementPartialsKernel<<<partialCount,
                                                REDUCTION_BLOCK_SIZE>>>(
                d_pointMovement, count, d_movementPartials,
                d_convergenceState);
            checkCuda(cudaGetLastError(),
                      "reducePointMovementPartialsKernel launch");
            finalizePointMovementPartialsKernel<<<1, REDUCTION_BLOCK_SIZE>>>(
                d_movementPartials, partialCount, count, d_convergenceState,
                meanMovementThreshold, maxMovementThreshold,
                stableChecksRequired, resampled ? 1 : 0, iter + 1);
            checkCuda(cudaGetLastError(),
                      "finalizePointMovementPartialsKernel launch");
        }
        else
        {
            reducePointMovementKernel<<<1, REDUCTION_BLOCK_SIZE>>>(
                d_pointMovement, count, d_convergenceState,
                meanMovementThreshold, maxMovementThreshold,
                stableChecksRequired, resampled ? 1 : 0, iter + 1);
            checkCuda(cudaGetLastError(), "reducePointMovementKernel launch");
        }

        const bool reportIteration =
            ((iter + 1) % m_resampleInterval == 0) ||
            (iter == maxIterations - 1);
        const bool pollConvergence =
            reportIteration ||
            ((iter + 1) % CONVERGENCE_POLL_INTERVAL == 0);
        MovementConvergenceState hostConvergenceState{};
        if (pollConvergence)
        {
            checkCuda(cudaMemcpy(&hostConvergenceState, d_convergenceState,
                                 sizeof(MovementConvergenceState),
                                 cudaMemcpyDeviceToHost),
                      "copy convergence state");
        }
        const bool converged = hostConvergenceState.converged != 0;
        const bool movementStable =
            hostConvergenceState.meanMovement <= meanMovementThreshold &&
            hostConvergenceState.maxMovement <= maxMovementThreshold;
        if (reportIteration || converged)
        {
            hostPoints.resize(count);
            checkCuda(cudaMemcpy(hostPoints.data(), d_pointsIn,
                                 count * sizeof(float2), cudaMemcpyDeviceToHost),
                       "copy contour for visualization");
            std::vector<cv::Point2f> contour(count);
            for (int i = 0; i < count; ++i)
                contour[i] = cv::Point2f(hostPoints[i].x, hostPoints[i].y);
            m_snakePoints = convertToIntegerPoints(contour);

            const int reportedIteration =
                converged ? hostConvergenceState.convergenceIteration
                          : iter + 1;
            visualizeProgress(m_snakePoints, reportedIteration);
            std::cout << std::fixed << std::setprecision(4)
                      << "GPU iteration " << reportedIteration
                      << ": mean movement="
                      << hostConvergenceState.meanMovement
                      << " px, max movement="
                      << hostConvergenceState.maxMovement
                      << " px, stable checks="
                      << hostConvergenceState.stableChecks << "/"
                      << stableChecksRequired << ", status="
                      << (converged ? "converged"
                                    : movementStable ? "stable" : "moving")
                      << ".\n";
        }
        if (converged)
        {
            break;
        }
    }

    // Ensure the returned contour reflects the final GPU state, including any
    // iterations after the last scheduled visualization point.
    hostPoints.resize(count);
    if (count > 0)
    {
        checkCuda(cudaMemcpy(hostPoints.data(), d_pointsIn,
                             count * sizeof(float2), cudaMemcpyDeviceToHost),
                  "copy final contour");
    }
    std::vector<cv::Point2f> finalContour(count);
    for (int i = 0; i < count; ++i)
        finalContour[i] = cv::Point2f(hostPoints[i].x, hostPoints[i].y);
    m_snakePoints = convertToIntegerPoints(finalContour);
    const auto evolutionEnd = std::chrono::high_resolution_clock::now();
    const double evolutionWallTime = std::chrono::duration<double, std::milli>(
        evolutionEnd - evolutionStart).count();

    // Release GPU buffers used by the active contour evolution.
    checkCuda(cudaFree(d_gradMag), "cudaFree d_gradMag");
    // Resampling may replace either allocation; release the current owners.
    checkCuda(cudaFree(d_pointsIn), "cudaFree d_pointsIn");
    checkCuda(cudaFree(d_pointsOut), "cudaFree d_pointsOut");
    checkCuda(cudaFree(d_centroid), "cudaFree d_centroid");
    checkCuda(cudaFree(d_pointMovement), "cudaFree d_pointMovement");
    checkCuda(cudaFree(d_movementPartials), "cudaFree d_movementPartials");
    checkCuda(cudaFree(d_convergenceState),
              "cudaFree d_convergenceState");

    // End timing the evolution and setup phases.
    const auto finishedTime = std::chrono::high_resolution_clock::now();
    const double totalActiveTime = std::chrono::duration<double, std::milli>(
        finishedTime - setupStart).count();

    const double setupTime = std::chrono::duration<double, std::milli>(
        evolutionStart - setupStart).count();

    std::cout << "GPU setup time: " << setupTime << " ms\n";
    std::cout << "GPU evolution wall time: "
              << evolutionWallTime << " ms\n";
    std::cout << "GPU total active time: "
              << totalActiveTime << " ms\n";

    std::cout << "Finished Active Contour.\n";
}
