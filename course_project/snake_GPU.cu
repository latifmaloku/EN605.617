#include "snake_GPU.hpp"
#include "snake_constants.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <cuda_runtime.h>
#include <chrono>
#include <cfloat>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <utility>

namespace
{
    using namespace SnakeConstants;
    // number of iterations to wait before checking for convergence
    constexpr int CONVERGENCE_POLL_INTERVAL = 16;
        // Gaussian kernel weights for separable convolution.
    __constant__ float d_gaussian[GAUSSIAN_SIZE];
    // hold the convergence state of the snake movement.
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



    // Reports CUDA errors and exit when GPU operation fails.
    void checkCuda(cudaError_t result, const char *msg)
    {
        if (result != cudaSuccess)
        {
            std::cerr << "CUDA Error (" << msg << "): " << cudaGetErrorString(result) << "\n";
            std::exit(EXIT_FAILURE);
        }
    }

    // Copies a float2 contour from the GPU and converts it to OpenCV points.
    std::vector<cv::Point2f> copyContourFromGpu(
        float2 *devicePoints,
        int count,
        std::vector<float2> &hostPoints,
        const char *copyMessage)
    {
        hostPoints.resize(count);
        if (count > 0)
        {
            checkCuda(cudaMemcpy(hostPoints.data(), devicePoints,
                                 count * sizeof(float2),
                                 cudaMemcpyDeviceToHost),
                      copyMessage);
        }
        std::vector<cv::Point2f> contour(count);
        for (int i = 0; i < count; ++i)
            contour[i] = cv::Point2f(hostPoints[i].x, hostPoints[i].y);
        return contour;
    }

    // Resamples a GPU contour and reallocates buffers when the point count grows.
    int resampleGpuContour(float2 *&dPointsIn,
                           float2 *&dPointsOut,
                           float *&dPointMovement,
                           int count,
                           int &capacity,
                           int &movementCapacity,
                           std::vector<float2> &hostPoints,
                           float spacing)
    {
        hostPoints.resize(count);
        checkCuda(cudaMemcpy(hostPoints.data(), dPointsIn,
                             count * sizeof(float2),
                             cudaMemcpyDeviceToHost),
                  "copy contour for shared resampling");
        std::vector<cv::Point2f> hostContour(count);
        for (int i = 0; i < count; ++i)
            hostContour[i] = cv::Point2f(hostPoints[i].x, hostPoints[i].y);
        const std::vector<cv::Point2f> resampledContour =
            Snake_GPU::resampleClosedContour(hostContour, spacing);
        const int newCount = static_cast<int>(resampledContour.size());
        std::vector<float2> resampledPoints(newCount);
        for (int i = 0; i < newCount; ++i)
        {
            resampledPoints[i] =
                make_float2(resampledContour[i].x, resampledContour[i].y);
        }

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
            checkCuda(cudaFree(dPointsIn),
                      "free old input contour after resize");
            checkCuda(cudaFree(dPointsOut),
                      "free old output contour after resize");
            dPointsIn = resizedPointsIn;
            dPointsOut = resizedPointsOut;
            capacity = newCapacity;

            if (capacity > movementCapacity)
            {
                float *resizedMovement = nullptr;
                checkCuda(cudaMalloc(&resizedMovement,
                                     capacity * sizeof(float)),
                          "allocate resized point movement buffer");
                checkCuda(cudaFree(dPointMovement),
                          "free old point movement buffer");
                dPointMovement = resizedMovement;
                movementCapacity = capacity;
            }
        }
        else if (newCount > 0)
        {
            checkCuda(cudaMemcpy(dPointsOut, resampledPoints.data(),
                                 newCount * sizeof(float2),
                                 cudaMemcpyHostToDevice),
                      "copy resampled contour to GPU");
            std::swap(dPointsIn, dPointsOut);
        }

        return newCount;
    }

    // Clamps a value to the range [low, high] on the device, so that coordinates do not go out of bounds.
    __device__ inline int clampDevice(int value, int low, int high)
    {
        return max(low, min(value, high));
    }

    // Applies the horizontal pass of the separable Gaussian blur.
    __global__ void gaussianHorizontalKernel(const unsigned char *src,
                                             float *dst, int cols, int rows)
    {
        //Load a tile of the image into shared memory, including a border for the Gaussian radius.
        __shared__ unsigned char tile
            [CUDA_IMAGE_BLOCK_DIM_Y]
            [CUDA_IMAGE_BLOCK_DIM_X + 2 * GAUSSIAN_RADIUS];
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        const int tileStartX = blockIdx.x * blockDim.x;

        for (int tileX = threadIdx.x;
             tileX < blockDim.x + 2 * GAUSSIAN_RADIUS;
             tileX += blockDim.x)
        {
            // avoid out-of-bounds access by clamping the source coordinates to the image dimensions
            const int sourceX = clampDevice(
                tileStartX + tileX - GAUSSIAN_RADIUS, 0, cols - 1);
            // load the pixel value into shared memory, or 0 if out of bounds
            tile[threadIdx.y][tileX] =
                y < rows ? src[y * cols + sourceX] : 0;
        }
        __syncthreads();
        if (x >= cols || y >= rows)
            return;

        float sum = 0.0f;
        // apply guassian 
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
        //Load a tile of the image into shared memory, including a border for the Gaussian radius.
        __shared__ float tile
            [CUDA_IMAGE_BLOCK_DIM_Y + 2 * GAUSSIAN_RADIUS]
            [CUDA_IMAGE_BLOCK_DIM_X];
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        const int tileStartY = blockIdx.y * blockDim.y;
        // load neighboring pixels
        for (int tileY = threadIdx.y;
             tileY < blockDim.y + 2 * GAUSSIAN_RADIUS;
             tileY += blockDim.y)
        {
            // avoid out-of-bounds access by clamping the source coordinates to the image dimensions
            const int sourceY = clampDevice(
                tileStartY + tileY - GAUSSIAN_RADIUS, 0, rows - 1);
            tile[tileY][threadIdx.x] =
                x < cols ? src[sourceY * cols + x] : 0.0f;
        }
        __syncthreads();
        if (x >= cols || y >= rows)
            return;

        float sum = 0.0f;
        // apply gaussian filter
        for (int k = -GAUSSIAN_RADIUS; k <= GAUSSIAN_RADIUS; ++k)
        {
            
            sum += d_gaussian[k + GAUSSIAN_RADIUS] *
                   tile[threadIdx.y + k + GAUSSIAN_RADIUS][threadIdx.x];
        }
        dst[y * cols + x] = sum;
    }

    // Computes the Sobel gradient magnitude from gaussian blurred image
    __global__ void sobelMagnitudeKernel(const float *blurred, float *magnitude,
                                         int cols, int rows)
    {
        //Load a tile of the image into shared memory, including a pixel border for the Sobel operator
        __shared__ float tile[CUDA_IMAGE_BLOCK_DIM_Y + 2]
                             [CUDA_IMAGE_BLOCK_DIM_X + 2];
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        const int tileThread = threadIdx.y * blockDim.x + threadIdx.x;
        const int tileElements = (blockDim.x + 2) * (blockDim.y + 2);
        // load neighboring pixels into shared memory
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
        // get the neighboring pixel values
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
        // compute the Sobel gradients
        const float gx = -a + c - 2.0f * d + 2.0f * f - g + j;
        const float gy = -a - 2.0f * b - c + g + 2.0f * h + j;
        magnitude[y * cols + x] = hypotf(gx, gy);
    }
    // Reduces the gradient magnitude to find the maximum value
    __global__ void reduceGradientMaxKernel(const float *gradient,
                                            float *partialMax, int count)
    {
        // Use shared memory to store the maximum values for the block between threads
        __shared__ float blockMax[CUDA_THREADS_PER_BLOCK];
        const int tid = threadIdx.x;
        float maxValue = 0.0f;
        // get local max for each thread
        for (int i = blockIdx.x * blockDim.x + tid; i < count;
             i += gridDim.x * blockDim.x)
        {
            maxValue = fmaxf(maxValue, gradient[i]);
        }
        blockMax[tid] = maxValue;
        __syncthreads();
        // get max value for block using parallel reduction
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                blockMax[tid] = fmaxf(blockMax[tid], blockMax[tid + stride]);
            __syncthreads();
        }
        // Thread 0 stores the maximum value found by this block
        if (tid == 0)
            partialMax[blockIdx.x] = blockMax[0];
    }
    // Reduces the partial maximum values to a single maximum value
    __global__ void reducePartialMaxKernel(const float *partialMax,
                                           int partialCount, float *maxValue)
    {
        // Use shared memory to store the maximum values for the block
        __shared__ float blockMax[CUDA_THREADS_PER_BLOCK];
        const int tid = threadIdx.x;
        float localMax = 0.0f;
        for (int i = tid; i < partialCount; i += blockDim.x)
            localMax = fmaxf(localMax, partialMax[i]);
        blockMax[tid] = localMax;
        __syncthreads(); // wait for all threads to finish
        // get max value for block using parallel reduction
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
        {
            if (tid < stride)
                blockMax[tid] = fmaxf(blockMax[tid], blockMax[tid + stride]);
            __syncthreads();
        }
        // Thread 0 stores the final maximum gradient value across the entire image
        if (tid == 0)
            *maxValue = blockMax[0];
    }

    // Normalizes the gradient magnitude to the range [0, 1].
    __global__ void normalizeGradientKernel(float *gradient, int count,
                                            const float *maxValue)
    {
        // have one thread load the maximum value into shared memory for all threads in the block to use
        __shared__ float blockMaximum;
        if (threadIdx.x == 0)
            blockMaximum = *maxValue;
        __syncthreads();
        // normalize the gradient values for each pixel in the image
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < count)
        {
            gradient[idx] = (blockMaximum > ENERGY_EPSILON)
                                ? gradient[idx] / blockMaximum
                                : 0.0f;
        }
    }

    // Computes the gradient magnitude of the input image on the GPU
    float *computeGradientMagnitudeGPU(const cv::Mat &gray,
                                       const float *weights)
    {
        // Allocate GPU memory for the grayscale image, gradient magnitude, and workspace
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
            (count - 1) / CUDA_THREADS_PER_BLOCK + 1,
            CUDA_MAX_GRADIENT_REDUCTION_BLOCKS);
        const size_t workspaceBytes =
            floatOffset +
            (2 * static_cast<size_t>(count) + partialCount + 1) *
                sizeof(float);
        unsigned char *d_gray = nullptr;
        // Allocate workspace for the grayscale image, blurred image, and gradient magnitude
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

        const dim3 block(CUDA_IMAGE_BLOCK_DIM_X, CUDA_IMAGE_BLOCK_DIM_Y);
        const dim3 grid((cols + block.x - 1) / block.x,
                        (rows + block.y - 1) / block.y);
        // Launch the Gaussian blur and Sobel gradient magnitude kernels
        gaussianHorizontalKernel<<<grid, block>>>(d_gray, d_blurTemp, cols, rows);
        checkCuda(cudaGetLastError(), "gaussianHorizontalKernel launch");
        gaussianVerticalKernel<<<grid, block>>>(d_blurTemp, d_blurred, cols, rows);
        checkCuda(cudaGetLastError(), "gaussianVerticalKernel launch");
        sobelMagnitudeKernel<<<grid, block>>>(d_blurred, d_gradient, cols, rows);
        checkCuda(cudaGetLastError(), "sobelMagnitudeKernel launch");
        // Launch the reduction kernels to find the maximum gradient value and normalize the gradient magnitude
        reduceGradientMaxKernel<<<partialCount, CUDA_THREADS_PER_BLOCK>>>(
            d_gradient, d_partialMax, count);
        checkCuda(cudaGetLastError(), "reduceGradientMaxKernel launch");
        reducePartialMaxKernel<<<1, CUDA_THREADS_PER_BLOCK>>>(
            d_partialMax, partialCount, d_maxValue);
        checkCuda(cudaGetLastError(), "reducePartialMaxKernel launch");
        normalizeGradientKernel<<<
            (count - 1) / CUDA_THREADS_PER_BLOCK + 1,
            CUDA_THREADS_PER_BLOCK>>>(
            d_gradient, count, d_maxValue);
        checkCuda(cudaGetLastError(), "normalizeGradientKernel launch");

        checkCuda(cudaFree(d_workspace), "cudaFree gradient workspace");
        // Return the pointer to the gradient magnitude on the GPU
        return d_gradient;
    }
    // Updates the convergence state based on the mean and maximum movement of the snake points
    __device__ inline void updateConvergenceState(
        MovementConvergenceState *state, float movementSum,
        float movementMax, int count, float meanThreshold,
        float maxThreshold, int stableChecksRequired, int resampled,
        int iteration)
    {
        // Update the mean and maximum movement values in the convergence state
        state->meanMovement = movementSum / count;
        state->maxMovement = movementMax;
        if (resampled)
            state->stableChecks = 0;
        // Check if the movement is stable based on the thresholds and update the stable checks count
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

    // compute centroid, average of all points, using warp reductions and one block for all points
    __global__ void computeCentroidKernel(
        const float2 *points, int n, float2 *centroid,
        const MovementConvergenceState *convergenceState)
    {
        if (convergenceState->converged)
            return;
        // Use shared memory to store the sum of x and y coordinates for each warp
        __shared__ float warpSumX[CUDA_MAX_WARPS_PER_BLOCK];
        __shared__ float warpSumY[CUDA_MAX_WARPS_PER_BLOCK];
        // Identify the thread index, lane, and warp for the current thread
        const int tid = threadIdx.x;
        const int lane = tid % CUDA_WARP_SIZE;
        const int warp = tid / CUDA_WARP_SIZE;
        const unsigned int mask = __activemask();
        float sumX = 0.0f;
        float sumY = 0.0f;
        for (int i = tid; i < n; i += blockDim.x)
        {
            sumX += points[i].x;
            sumY += points[i].y;
        }
        // compute the sum of x and y coordinates for each warp using warp-level reductions
        // This allows threads to exchange values directly avoidng need for global mem
        for (int offset = CUDA_WARP_SIZE / 2; offset > 0; offset >>= 1)
        {
            sumX += __shfl_down_sync(mask, sumX, offset);
            sumY += __shfl_down_sync(mask, sumY, offset);
        }
        // store results
        if (lane == 0)
        {
            warpSumX[warp] = sumX;
            warpSumY[warp] = sumY;
        }
        __syncthreads();
        // combine the results from all warps to compute the final centroid
        if (warp == 0)
        {
            sumX = lane < CUDA_MAX_WARPS_PER_BLOCK
                       ? warpSumX[lane]
                       : 0.0f;
            sumY = lane < CUDA_MAX_WARPS_PER_BLOCK
                       ? warpSumY[lane]
                       : 0.0f;
            for (int offset = CUDA_WARP_SIZE / 2;
                 offset > 0; offset >>= 1)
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
        // If the snake has already converged, copy the input point to the output and set movement to 0
        if (convergenceState->converged)
        {
            if (tid == 0)
            {
                pointsOut[i] = pointsIn[i];
                pointMovement[i] = 0.0f;
            }
            return;
        }
        // Identify the thread index, lane, and warp for the current thread
        const int lane = tid % CUDA_WARP_SIZE;
        const int warp = tid / CUDA_WARP_SIZE;
        const int warpCount =
            (blockDim.x + CUDA_WARP_SIZE - 1) / CUDA_WARP_SIZE;
        const unsigned int mask = __activemask();
        const int windowDim = 2 * windowRadius + 1;
        // Use shared memory to store the previous, current, and next points
        __shared__ float2 sharedPrev;
        __shared__ float2 sharedCurr;
        __shared__ float2 sharedNext;
        __shared__ float sharedNormalX;
        __shared__ float sharedNormalY;
        __shared__ int sharedBaseX;
        __shared__ int sharedBaseY;
        // Use shared memory to store the maximum continuity, curvature, and energy values for each warp
        __shared__ float warpMaxCont[CUDA_MAX_UPDATE_WARPS];
        __shared__ float warpMaxCurv[CUDA_MAX_UPDATE_WARPS];
        __shared__ float warpBestEnergy[CUDA_MAX_UPDATE_WARPS];
        __shared__ int warpBestIndex[CUDA_MAX_UPDATE_WARPS];
        // Compute the previous, current, and next points for the current snake point
        // and have all threads wait for the shared values to be computed before proceeding
        if (tid == 0)
        {
            // previous and next contour points 
            const int prev = (i - 1 + n) % n;
            const int next = (i + 1) % n;
            sharedPrev = pointsIn[prev];
            sharedCurr = pointsIn[i];
            sharedNext = pointsIn[next];
            sharedBaseX = __float2int_rn(sharedCurr.x);
            sharedBaseY = __float2int_rn(sharedCurr.y);
            // caluclate contour direction
            const float tx = sharedNext.x - sharedPrev.x;
            const float ty = sharedNext.y - sharedPrev.y;
            const float tangentLength = hypotf(tx, ty);
            sharedNormalX = 0.0f;
            sharedNormalY = 0.0f;
            // compute the normal vector to the contour direction and ensure it points towards the centroid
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

        // Each thread evaluates a different candidate position in the search window
        float cont = 0.0f;
        float curv = 0.0f;
        float eBalloon = 0.0f;
        float eImg = 0.0f;

        if (tid < windowSize)
        {
            // Convert the thread ID into X/Y offsets within the search window
            const int dy = (tid / windowDim) - windowRadius;
            const int dx = (tid % windowDim) - windowRadius;

            // Calculate the candidate pixel position and keep it inside the image boundaries
            const float candidateX = static_cast<float>(
                clampDevice(sharedBaseX + dx, 1, cols - 2));
            const float candidateY = static_cast<float>(
                clampDevice(sharedBaseY + dy, 1, rows - 2));

            // Calculate continuity energy based on distances to neighboring contour points
            const float distPrevX = candidateX - sharedPrev.x;
            const float distPrevY = candidateY - sharedPrev.y;
            const float distNextX = sharedNext.x - candidateX;
            const float distNextY = sharedNext.y - candidateY;
            cont = distPrevX * distPrevX + distPrevY * distPrevY +
                distNextX * distNextX + distNextY * distNextY;

            // Calculate curvature energy to penalize sharp bends in the contour
            const float d2x = sharedPrev.x - 2.0f * candidateX + sharedNext.x;
            const float d2y = sharedPrev.y - 2.0f * candidateY + sharedNext.y;
            curv = d2x * d2x + d2y * d2y;

            // Calculate balloon energy using movement relative to the contour normal
            const float moveX = candidateX - sharedCurr.x;
            const float moveY = candidateY - sharedCurr.y;
            eBalloon = -(moveX * sharedNormalX + moveY * sharedNormalY) /
                    windowRadius;

            // Retrieve the gradient magnitude at the candidate pixel to calculate image energy
            const int pixelX =
                clampDevice(__float2int_rn(candidateX), 1, cols - 2);
            const int pixelY =
                clampDevice(__float2int_rn(candidateY), 1, rows - 2);
            eImg = -gradMag[pixelY * cols + pixelX];
        }


        
        // start with each thread's continuity and curvature values
        float maxCont = cont;
        float maxCurv = curv;

        // get the number of threads in the warp
        const int warpWidth =
            blockDim.x < CUDA_WARP_SIZE ? blockDim.x : CUDA_WARP_SIZE;

        // find the maximum values within each warp using shuffle operations
        for (int offset = warpWidth / 2; offset > 0; offset >>= 1)
        {
            maxCont = fmaxf(maxCont,
                            __shfl_down_sync(mask, maxCont, offset));
            maxCurv = fmaxf(maxCurv,
                            __shfl_down_sync(mask, maxCurv, offset));
        }

        // if there are multiple warps, combine their maximum values
        if (warpCount > 1)
        {
            // first thread in each warp stores its results in shared memory
            if (lane == 0)
            {
                warpMaxCont[warp] = maxCont;
                warpMaxCurv[warp] = maxCurv;
            }

            // wait for all warps to finish storing their results
            __syncthreads();

            float blockMaxCont = 0.0f;
            float blockMaxCurv = 0.0f;

            // first lane combines the maximum values from all warps
            if (lane == 0)
            {
                for (int w = 0; w < warpCount; ++w)
                {
                    blockMaxCont = fmaxf(blockMaxCont, warpMaxCont[w]);
                    blockMaxCurv = fmaxf(blockMaxCurv, warpMaxCurv[w]);
                }
            }

            // share the final maximum values with the other threads in each warp
            maxCont = __shfl_sync(mask, blockMaxCont, 0);
            maxCurv = __shfl_sync(mask, blockMaxCurv, 0);
        }
        else
        {
            // if there is only one warp, share its maximum values with all threads
            maxCont = __shfl_sync(mask, maxCont, 0);
            maxCurv = __shfl_sync(mask, maxCurv, 0);
        }

        // give inactive threads the highest possible energy so they cannot be selected
        float energy = FLT_MAX;
        if (tid < windowSize)
        {
            // combine the normalized continuity and curvature energies with balloon and image energies
            energy = alpha * (cont / fmaxf(ENERGY_EPSILON, maxCont)) +
                     beta * (curv / fmaxf(ENERGY_EPSILON, maxCurv)) +
                     balloonWeight * eBalloon + gamma * eImg;
        }

        // start with each thread's candidate index and energy
        int bestIndex = tid;
        float bestEnergy = energy;

        // find the lowest energy candidate within each warp using shuffle operations
        for (int offset = warpWidth / 2; offset > 0; offset >>= 1)
        {
            const float otherEnergy =
                __shfl_down_sync(mask, bestEnergy, offset);
            const int otherIndex = __shfl_down_sync(mask, bestIndex, offset);

            // keep the candidate with lower energy, using the lower index if energies match
            if (otherEnergy < bestEnergy ||
                (otherEnergy == bestEnergy && otherIndex < bestIndex))
            {
                bestEnergy = otherEnergy;
                bestIndex = otherIndex;
            }
        }


        // combine the best candidate from each warp to find the best one across the whole block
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

        // thread 0 uses the winning candidate to update the contour point and calculate how far it moved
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

    // reduce contour point movements and check whether the snake has stabilized
    __global__ void reducePointMovementKernel(
        const float *pointMovement, int count,
        MovementConvergenceState *convergenceState,
        float meanThreshold, float maxThreshold, int stableChecksRequired,
        int resampled, int iteration)
    {
        // shared memory stores the partial movement results from each warp
        __shared__ float warpSums[CUDA_MAX_WARPS_PER_BLOCK];
        __shared__ float warpMaxima[CUDA_MAX_WARPS_PER_BLOCK];

        const int tid = threadIdx.x;
        const int lane = tid % CUDA_WARP_SIZE;
        const int warp = tid / CUDA_WARP_SIZE;

        if (convergenceState->converged)
            return;

        // each thread processes multiple contour points and tracks their total and maximum movement
        float movementSum = 0.0f;
        float movementMax = 0.0f;
        for (int i = tid; i < count; i += blockDim.x)
        {
            const float movement = pointMovement[i];
            movementSum += movement;
            movementMax = fmaxf(movementMax, movement);
        }

        // reduce movement values within each warp using shuffle operations
        const unsigned int mask = CUDA_FULL_WARP_MASK;
        for (int offset = CUDA_WARP_SIZE / 2; offset > 0; offset >>= 1)
        {
            movementSum += __shfl_down_sync(mask, movementSum, offset);
            movementMax = fmaxf(
                movementMax, __shfl_down_sync(mask, movementMax, offset));
        }

        // first thread in each warp stores its results in shared memory
        if (lane == 0)
        {
            warpSums[warp] = movementSum;
            warpMaxima[warp] = movementMax;
        }
        __syncthreads();

        // first warp combines the results from all warps to get the overall movement
        if (warp == 0)
        {
            movementSum = lane < CUDA_MAX_WARPS_PER_BLOCK
                            ? warpSums[lane]
                            : 0.0f;
            movementMax = lane < CUDA_MAX_WARPS_PER_BLOCK
                            ? warpMaxima[lane]
                            : 0.0f;
            for (int offset = CUDA_WARP_SIZE / 2;
                offset > 0; offset >>= 1)
            {
                movementSum += __shfl_down_sync(mask, movementSum, offset);
                movementMax = fmaxf(
                    movementMax, __shfl_down_sync(mask, movementMax, offset));
            }

            // one thread updates the convergence state using the overall movement
            if (lane == 0)
            {
                updateConvergenceState(
                    convergenceState, movementSum, movementMax, count,
                    meanThreshold, maxThreshold, stableChecksRequired,
                    resampled, iteration);
            }
        }
    }

    // calculate partial movement sums and maximums for each block
    __global__ void reducePointMovementPartialsKernel(
        const float *pointMovement, int count, float2 *partials,
        const MovementConvergenceState *convergenceState)
    {
        if (convergenceState->converged)
            return;

        // shared memory stores the partial results from each warp
        __shared__ float warpSums[CUDA_MAX_WARPS_PER_BLOCK];
        __shared__ float warpMaxima[CUDA_MAX_WARPS_PER_BLOCK];

        const int tid = threadIdx.x;
        const int lane = tid % CUDA_WARP_SIZE;
        const int warp = tid / CUDA_WARP_SIZE;

        // each block processes a portion of the contour points
        float movementSum = 0.0f;
        float movementMax = 0.0f;
        for (int i = blockIdx.x * blockDim.x + tid; i < count;
            i += gridDim.x * blockDim.x)
        {
            const float movement = pointMovement[i];
            movementSum += movement;
            movementMax = fmaxf(movementMax, movement);
        }

        // reduce movement values within each warp using shuffle operations
        const unsigned int mask = CUDA_FULL_WARP_MASK;
        for (int offset = CUDA_WARP_SIZE / 2; offset > 0; offset >>= 1)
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

        // first warp combines the results from all warps in the block
        if (warp == 0)
        {
            movementSum = lane < CUDA_MAX_WARPS_PER_BLOCK
                            ? warpSums[lane]
                            : 0.0f;
            movementMax = lane < CUDA_MAX_WARPS_PER_BLOCK
                            ? warpMaxima[lane]
                            : 0.0f;
            for (int offset = CUDA_WARP_SIZE / 2;
                offset > 0; offset >>= 1)
            {
                movementSum += __shfl_down_sync(mask, movementSum, offset);
                movementMax = fmaxf(
                    movementMax, __shfl_down_sync(mask, movementMax, offset));
            }

            // first thread writes this block's partial sum and maximum to global memory
            if (lane == 0)
                partials[blockIdx.x] = make_float2(movementSum, movementMax);
        }
    }

    // combine partial movement results from all blocks and check if the snake has converged
    __global__ void finalizePointMovementPartialsKernel(
        const float2 *partials, int partialCount, int count,
        MovementConvergenceState *convergenceState,
        float meanThreshold, float maxThreshold, int stableChecksRequired,
        int resampled, int iteration)
    {
        // shared memory stores the partial results from each warp
        __shared__ float warpSums[CUDA_MAX_WARPS_PER_BLOCK];
        __shared__ float warpMaxima[CUDA_MAX_WARPS_PER_BLOCK];

        const int tid = threadIdx.x;
        const int lane = tid % CUDA_WARP_SIZE;
        const int warp = tid / CUDA_WARP_SIZE;

        if (convergenceState->converged)
            return;

        // each thread processes partial results and combines their sums and maximums
        float movementSum = 0.0f;
        float movementMax = 0.0f;
        for (int i = tid; i < partialCount; i += blockDim.x)
        {
            movementSum += partials[i].x;
            movementMax = fmaxf(movementMax, partials[i].y);
        }

        // reduce movement values within each warp using shuffle operations
        const unsigned int mask = CUDA_FULL_WARP_MASK;
        for (int offset = CUDA_WARP_SIZE / 2; offset > 0; offset >>= 1)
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

        // first warp combines the results from all warps in the block
        if (warp == 0)
        {
            movementSum = lane < CUDA_MAX_WARPS_PER_BLOCK
                            ? warpSums[lane]
                            : 0.0f;
            movementMax = lane < CUDA_MAX_WARPS_PER_BLOCK
                            ? warpMaxima[lane]
                            : 0.0f;
            for (int offset = CUDA_WARP_SIZE / 2;
                offset > 0; offset >>= 1)
            {
                movementSum += __shfl_down_sync(mask, movementSum, offset);
                movementMax = fmaxf(
                    movementMax, __shfl_down_sync(mask, movementMax, offset));
            }

            // one thread checks the final movement values and updates convergence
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



// initialize the GPU snake using the shared settings from Snake_Base
Snake_GPU::Snake_GPU(double alpha, double beta, double gamma,
                     double balloonWeight, int windowRadius,
                     int resampleInterval, float resampleSpacing,
                     float initialResampleSpacing, float gaussianSigma)
    : Snake_Base(alpha, beta, gamma, balloonWeight, windowRadius,
                 resampleInterval, resampleSpacing,
                 initialResampleSpacing, gaussianSigma) {}

void Snake_GPU::run(int maxIterations, float meanMovementThreshold,
                    float maxMovementThreshold, int stableChecksRequired)
{
    m_lastContourUpdateTimeMilliseconds = 0.0;
    if (!canRun(maxIterations, "Snake_GPU", meanMovementThreshold,
                maxMovementThreshold, stableChecksRequired))
    {
        return;
    }

    std::cout << "GPU initial contour points: " << m_snakePoints.size()
              << '\n';
    int resamplingCount = 0;

    // start timing and prepare the image for GPU processing
    const auto setupStart = std::chrono::high_resolution_clock::now();

    const int cols = m_image.cols;
    const int rows = m_image.rows;

    // convert the image to grayscale and calculate the gradient magnitude on the GPU
    const cv::Mat gray = convertToGray8(m_image);
    float gaussianWeights[SnakeConstants::GAUSSIAN_SIZE];
    buildGaussianKernel(m_gaussianSigma, gaussianWeights);
    float *d_gradMag = computeGradientMagnitudeGPU(gray, gaussianWeights);

    // allocate GPU buffers for the contour points and convergence tracking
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
                         CUDA_MAX_MOVEMENT_REDUCTION_BLOCKS * sizeof(float2)),
              "cudaMalloc d_movementPartials");
    checkCuda(cudaMalloc(&d_convergenceState,
                         sizeof(MovementConvergenceState)),
              "cudaMalloc d_convergenceState");
    checkCuda(cudaMemset(d_convergenceState, 0,
                         sizeof(MovementConvergenceState)),
              "initialize d_convergenceState");

    // convert the initial contour points and copy them from CPU memory to GPU memory
    const std::vector<cv::Point2f> initialPoints =
        convertToFloatPoints(m_snakePoints);
    std::vector<float2> hostPoints(count);
    for (int i = 0; i < count; ++i)
        hostPoints[i] = make_float2(initialPoints[i].x, initialPoints[i].y);
    checkCuda(cudaMemcpy(d_pointsA, hostPoints.data(), count * sizeof(float2),
                         cudaMemcpyHostToDevice), "copy initial contour to GPU");

    // set up input and output buffers for double-buffering
    float2 *d_pointsIn = d_pointsA;
    float2 *d_pointsOut = d_pointsB;
    double visualizationTime = 0.0;

    // calculate the search window size and choose a suitable block size
    const int windowSize =
        (2 * m_windowRadius + 1) * (2 * m_windowRadius + 1);
    int updateBlockSize = 1;
    while (updateBlockSize < windowSize)
        updateBlockSize *= 2;

    // warm up the CUDA context and kernels without changing the initial contour
    computeCentroidKernel<<<1, CUDA_THREADS_PER_BLOCK>>>(
        d_pointsIn, count, d_centroid, d_convergenceState);
    updateSnakeKernel<<<count, updateBlockSize>>>(
        d_pointsIn, d_pointsOut, d_gradMag, d_centroid,
        count, cols, rows,
        static_cast<float>(m_alpha), static_cast<float>(m_beta),
        static_cast<float>(m_gamma), static_cast<float>(m_balloonWeight),
        m_windowRadius, windowSize, d_pointMovement, d_convergenceState);
    checkCuda(cudaDeviceSynchronize(), "warmup GPU kernels");
    std::swap(d_pointsIn, d_pointsOut);
    std::swap(d_pointsIn, d_pointsOut);

    const auto contourUpdateStart = std::chrono::high_resolution_clock::now();
    int convergenceIteration = 0;

    // main loop: update the contour, measure movement and check for convergence
    for (int iter = 0; iter < maxIterations; ++iter)
    {
        bool resampled = false;

        // periodically resample the contour to maintain consistent point spacing
        if (iter > 0 && iter % m_resampleInterval == 0 &&
            count > RESAMPLE_POINT_THRESHOLD)
        {
            const int newCount = resampleGpuContour(
                d_pointsIn, d_pointsOut, d_pointMovement,
                count, capacity, movementCapacity, hostPoints,
                m_resampleSpacing);
            count = newCount;
            ++resamplingCount;
            resampled = true;
            if (count < SnakeConstants::MIN_CONTOUR_POINTS)
                break;
        }

        // calculate the current contour centroid and update each
        computeCentroidKernel<<<1, CUDA_THREADS_PER_BLOCK>>>(
            d_pointsIn, count, d_centroid, d_convergenceState);
        checkCuda(cudaGetLastError(), "computeCentroidKernel launch");

        updateSnakeKernel<<<count, updateBlockSize>>>(
            d_pointsIn, d_pointsOut, d_gradMag, d_centroid,
            count, cols, rows,
            static_cast<float>(m_alpha), static_cast<float>(m_beta),
            static_cast<float>(m_gamma), static_cast<float>(m_balloonWeight),
            m_windowRadius, windowSize, d_pointMovement,
            d_convergenceState);
        checkCuda(cudaGetLastError(), "updateSnakeKernel launch");

        // swap buffers so the newly updated contour becomes the input for the next iteration
        std::swap(d_pointsIn, d_pointsOut);

        // reduce point movement to measure overall contour movement and check convergence
        if (count > CUDA_MULTI_BLOCK_MOVEMENT_THRESHOLD)
        {
            const int partialCount = std::min(
                (count - 1) / CUDA_THREADS_PER_BLOCK + 1,
                CUDA_MAX_MOVEMENT_REDUCTION_BLOCKS);
            reducePointMovementPartialsKernel<<<partialCount,
                                                CUDA_THREADS_PER_BLOCK>>>(
                d_pointMovement, count, d_movementPartials,
                d_convergenceState);
            checkCuda(cudaGetLastError(),
                      "reducePointMovementPartialsKernel launch");
            finalizePointMovementPartialsKernel<<<
                1, CUDA_THREADS_PER_BLOCK>>>(
                d_movementPartials, partialCount, count, d_convergenceState,
                meanMovementThreshold, maxMovementThreshold,
                stableChecksRequired, resampled ? 1 : 0, iter + 1);
            checkCuda(cudaGetLastError(),
                      "finalizePointMovementPartialsKernel launch");
        }
        else
        {
            reducePointMovementKernel<<<1, CUDA_THREADS_PER_BLOCK>>>(
                d_pointMovement, count, d_convergenceState,
                meanMovementThreshold, maxMovementThreshold,
                stableChecksRequired, resampled ? 1 : 0, iter + 1);
            checkCuda(cudaGetLastError(), "reducePointMovementKernel launch");
        }

        // periodically copy convergence information back to the CPU instead of checking every iteration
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

        // copy the contour to the CPU when it is time to visualize progress or the snake has converged
        if (reportIteration || converged)
        {
            const auto visualizationStart =
                std::chrono::high_resolution_clock::now();
            const std::vector<cv::Point2f> contour =
                copyContourFromGpu(d_pointsIn, count, hostPoints,
                                   "copy contour for visualization");
            m_snakePoints = convertToIntegerPoints(contour);

            const int reportedIteration =
                converged ? hostConvergenceState.convergenceIteration
                          : iter + 1;
            const bool progressWindowOpen =
                visualizeProgress(m_snakePoints, reportedIteration);
            visualizationTime += std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() -
                visualizationStart).count();
            if (!progressWindowOpen)
                break;
        }
        if (converged)
        {
            convergenceIteration = hostConvergenceState.convergenceIteration;
            break;
        }
    }

    // copy the final contour from GPU memory back to the CPU
    const std::vector<cv::Point2f> finalContour =
        copyContourFromGpu(d_pointsIn, count, hostPoints,
                           "copy final contour");
    m_snakePoints = convertToIntegerPoints(finalContour);

    // calculate contour update time separately from visualization time
    const auto contourUpdateEnd = std::chrono::high_resolution_clock::now();
    const double contourUpdateWallTime =
        std::chrono::duration<double, std::milli>(
            contourUpdateEnd - contourUpdateStart).count();
    const double contourUpdateTime =
        std::max(0.0, contourUpdateWallTime - visualizationTime);
    m_lastContourUpdateTimeMilliseconds = contourUpdateTime;

    // release the GPU memory used during contour evolution
    checkCuda(cudaFree(d_gradMag), "cudaFree d_gradMag");
    checkCuda(cudaFree(d_pointsIn), "cudaFree d_pointsIn");
    checkCuda(cudaFree(d_pointsOut), "cudaFree d_pointsOut");
    checkCuda(cudaFree(d_centroid), "cudaFree d_centroid");
    checkCuda(cudaFree(d_pointMovement), "cudaFree d_pointMovement");
    checkCuda(cudaFree(d_movementPartials), "cudaFree d_movementPartials");
    checkCuda(cudaFree(d_convergenceState),
              "cudaFree d_convergenceState");

    const double setupTime = std::chrono::duration<double, std::milli>(
        contourUpdateStart - setupStart).count();
    printRunSummary("GPU", resamplingCount, m_snakePoints.size(),
                    setupTime, contourUpdateTime, visualizationTime,
                    contourUpdateWallTime, convergenceIteration,
                    maxIterations);
}

