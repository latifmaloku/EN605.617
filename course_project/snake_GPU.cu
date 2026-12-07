#include "snake_GPU.hpp"
#include "snake_constants.hpp"
#include "fft_sharpening.cuh"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>
#include <chrono>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace
{
    using namespace SnakeConstants;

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

    // Removes consecutive duplicates and resamples the closed contour at equal distances along its perimeter.
    std::vector<cv::Point2f> resampleClosedContour(
        const std::vector<cv::Point> &rawPoints, float spacing)
    {
        std::vector<cv::Point2f> clean;
        clean.reserve(rawPoints.size());

        for (const cv::Point &p : rawPoints)
        {
            cv::Point2f q(static_cast<float>(p.x), static_cast<float>(p.y));
            if (clean.empty() || cv::norm(q - clean.back()) > GEOMETRY_EPSILON)
                clean.push_back(q);
        }

        if (clean.size() > 1 && cv::norm(clean.front() - clean.back()) <= GEOMETRY_EPSILON)
            clean.pop_back();
        if (clean.size() < 3)
            return clean;

        std::vector<float> lengths(clean.size());
        float perimeter = 0.0f;
        for (size_t i = 0; i < clean.size(); ++i)
        {
            lengths[i] = cv::norm(clean[(i + 1) % clean.size()] - clean[i]);
            perimeter += lengths[i];
        }
        if (perimeter <= GEOMETRY_EPSILON)
            return clean;

        const int outputCount = std::max(3, static_cast<int>(std::round(perimeter / spacing)));
        std::vector<cv::Point2f> output;
        output.reserve(outputCount);

        size_t segment = 0;
        float segmentStart = 0.0f;
        for (int i = 0; i < outputCount; ++i)
        {
            const float target = perimeter * static_cast<float>(i) / outputCount;
            while (segment + 1 < clean.size() &&
                   segmentStart + lengths[segment] < target)
            {
                segmentStart += lengths[segment];
                ++segment;
            }

            const float length = lengths[segment];
            const float t = (length > ENERGY_EPSILON)
                                ? (target - segmentStart) / length
                                : 0.0f;
            const cv::Point2f &a = clean[segment];
            const cv::Point2f &b = clean[(segment + 1) % clean.size()];
            output.emplace_back(a.x + t * (b.x - a.x),
                                a.y + t * (b.y - a.y));
        }
        return output;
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
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= cols || y >= rows)
            return;

        float sum = 0.0f;
        for (int k = -GAUSSIAN_RADIUS; k <= GAUSSIAN_RADIUS; ++k)
        {
            const int sx = clampDevice(x + k, 0, cols - 1);
            sum += d_gaussian[k + GAUSSIAN_RADIUS] * src[y * cols + sx];
        }
        dst[y * cols + x] = sum;
    }

    // Applies the vertical pass of the separable Gaussian blur.
    __global__ void gaussianVerticalKernel(const float *src,
                                           float *dst, int cols, int rows)
    {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= cols || y >= rows)
            return;

        float sum = 0.0f;
        for (int k = -GAUSSIAN_RADIUS; k <= GAUSSIAN_RADIUS; ++k)
        {
            const int sy = clampDevice(y + k, 0, rows - 1);
            sum += d_gaussian[k + GAUSSIAN_RADIUS] * src[sy * cols + x];
        }
        dst[y * cols + x] = sum;
    }

    // Computes the Sobel gradient magnitude from the blurred image.
    __global__ void sobelMagnitudeKernel(const float *blurred, float *magnitude,
                                         int cols, int rows)
    {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= cols || y >= rows)
            return;

        const int xm = clampDevice(x - 1, 0, cols - 1);
        const int xp = clampDevice(x + 1, 0, cols - 1);
        const int ym = clampDevice(y - 1, 0, rows - 1);
        const int yp = clampDevice(y + 1, 0, rows - 1);

        const float a = blurred[ym * cols + xm];
        const float b = blurred[ym * cols + x];
        const float c = blurred[ym * cols + xp];
        const float d = blurred[y * cols + xm];
        const float f = blurred[y * cols + xp];
        const float g = blurred[yp * cols + xm];
        const float h = blurred[yp * cols + x];
        const float j = blurred[yp * cols + xp];

        const float gx = -a + c - 2.0f * d + 2.0f * f - g + j;
        const float gy = -a - 2.0f * b - c + g + 2.0f * h + j;
        magnitude[y * cols + x] = hypotf(gx, gy);
    }

    // Normalizes the gradient magnitude to the range [0, 1].
    __global__ void normalizeGradientKernel(float *gradient, int count, float maxValue)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < count)
            gradient[idx] = (maxValue > ENERGY_EPSILON) ? gradient[idx] / maxValue : 0.0f;
    }

    // Creates and normalizes a separable Gaussian kernel.
    void buildGaussianKernel(float sigma, float *weights)
    {
        float sum = 0.0f;
        for (int i = -GAUSSIAN_RADIUS; i <= GAUSSIAN_RADIUS; ++i)
        {
            const float value = std::exp(-(i * i) / (2.0f * sigma * sigma));
            weights[i + GAUSSIAN_RADIUS] = value;
            sum += value;
        }
        for (int i = 0; i < GAUSSIAN_SIZE; ++i)
            weights[i] /= sum;
    }

    // Computes the gradient magnitude of the input image on the GPU.
    float *computeGradientMagnitudeGPU(const cv::Mat &image, float gaussianSigma)
    {
        cv::Mat gray;
        if (image.channels() == 3)
            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        else if (image.channels() == 4)
            cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
        else if (image.channels() == 1)
            gray = image.clone();
        else
            throw std::runtime_error("Input image must have 1, 3, or 4 channels.");

        if (gray.depth() != CV_8U)
            gray.convertTo(gray, CV_8U);
        if (!gray.isContinuous())
            gray = gray.clone();

        const int cols = gray.cols;
        const int rows = gray.rows;
        const int count = cols * rows;
        const size_t imageBytes = static_cast<size_t>(count) * sizeof(unsigned char);
        const size_t floatBytes = static_cast<size_t>(count) * sizeof(float);

        unsigned char *d_gray = nullptr;
        float *d_blurTemp = nullptr;
        float *d_blurred = nullptr;
        float *d_gradient = nullptr;

        checkCuda(cudaMalloc(&d_gray, imageBytes), "cudaMalloc d_gray");
        checkCuda(cudaMalloc(&d_blurTemp, floatBytes), "cudaMalloc d_blurTemp");
        checkCuda(cudaMalloc(&d_blurred, floatBytes), "cudaMalloc d_blurred");
        checkCuda(cudaMalloc(&d_gradient, floatBytes), "cudaMalloc d_gradient");
        checkCuda(cudaMemcpy(d_gray, gray.data, imageBytes, cudaMemcpyHostToDevice),
                  "copy grayscale image to GPU");

        float weights[GAUSSIAN_SIZE];
        buildGaussianKernel(gaussianSigma, weights);
        checkCuda(cudaMemcpyToSymbol(d_gaussian, weights, sizeof(weights)),
                  "copy Gaussian weights");

        const dim3 block(16, 16);
        const dim3 grid((cols + block.x - 1) / block.x,
                        (rows + block.y - 1) / block.y);
        gaussianHorizontalKernel<<<grid, block>>>(d_gray, d_blurTemp, cols, rows);
        checkCuda(cudaGetLastError(), "gaussianHorizontalKernel launch");
        gaussianVerticalKernel<<<grid, block>>>(d_blurTemp, d_blurred, cols, rows);
        checkCuda(cudaGetLastError(), "gaussianVerticalKernel launch");
        sobelMagnitudeKernel<<<grid, block>>>(d_blurred, d_gradient, cols, rows);
        checkCuda(cudaGetLastError(), "sobelMagnitudeKernel launch");

        thrust::device_ptr<float> gradientBegin(d_gradient);
        const float maxValue = thrust::reduce(gradientBegin, gradientBegin + count,
                                              0.0f, thrust::maximum<float>());
        normalizeGradientKernel<<<(count + 255) / 256, 256>>>(d_gradient, count, maxValue);
        checkCuda(cudaGetLastError(), "normalizeGradientKernel launch");

        checkCuda(cudaFree(d_gray), "cudaFree d_gray");
        checkCuda(cudaFree(d_blurTemp), "cudaFree d_blurTemp");
        checkCuda(cudaFree(d_blurred), "cudaFree d_blurred");
        return d_gradient;
    }

    // Computes the centroid of the current contour for balloon force direction.
    __global__ void computeCentroidKernel(const float2 *points, int n, float2 *centroid)
    {
        if (blockIdx.x == 0 && threadIdx.x == 0)
        {
            float x = 0.0f;
            float y = 0.0f;
            for (int i = 0; i < n; ++i)
            {
                x += points[i].x;
                y += points[i].y;
            }
            centroid->x = x / n;
            centroid->y = y / n;
        }
    }

    // Evaluates the local candidate energies and updates each contour point.
    __global__ void updateSnakeKernel(const float2 *pointsIn, float2 *pointsOut,
                                      const float *gradMag, const float2 *centroid,
                                      int n, int cols, int rows,
                                      float alpha, float beta, float gamma,
                                      float balloonWeight, int windowRadius,
                                      int windowSize, int *pointsMoved)
    {
        const int i = blockIdx.x;
        const int tid = threadIdx.x;
        if (i >= n || tid >= windowSize)
            return;

        const int windowDim = 2 * windowRadius + 1;
        __shared__ float eCont[49];
        __shared__ float eCurv[49];
        __shared__ float maxContShared[49];
        __shared__ float maxCurvShared[49];
        __shared__ float bestEnergyShared[49];
        __shared__ int bestIdxShared[49];

        const int prev = (i - 1 + n) % n;
        const int next = (i + 1) % n;
        const float2 pPrev = pointsIn[prev];
        const float2 pCurr = pointsIn[i];
        const float2 pNext = pointsIn[next];

        float tx = pNext.x - pPrev.x;
        float ty = pNext.y - pPrev.y;
        const float tangentLength = hypotf(tx, ty);
        float nxNorm = 0.0f;
        float nyNorm = 0.0f;
        if (tangentLength > ENERGY_EPSILON)
        {
            nxNorm = -ty / tangentLength;
            nyNorm = tx / tangentLength;
            const float toCenterX = centroid->x - pCurr.x;
            const float toCenterY = centroid->y - pCurr.y;
            if (nxNorm * toCenterX + nyNorm * toCenterY < 0.0f)
            {
                nxNorm = -nxNorm;
                nyNorm = -nyNorm;
            }
        }

        const int dy = (tid / windowDim) - windowRadius;
        const int dx = (tid % windowDim) - windowRadius;
        const float candidateX = static_cast<float>(clampDevice(
            __float2int_rn(pCurr.x + dx), 1, cols - 2));
        const float candidateY = static_cast<float>(clampDevice(
            __float2int_rn(pCurr.y + dy), 1, rows - 2));

        const float distPrevX = candidateX - pPrev.x;
        const float distPrevY = candidateY - pPrev.y;
        const float distNextX = pNext.x - candidateX;
        const float distNextY = pNext.y - candidateY;
        const float cont = distPrevX * distPrevX + distPrevY * distPrevY +
                           distNextX * distNextX + distNextY * distNextY;
        eCont[tid] = cont;
        maxContShared[tid] = cont;

        const float d2x = pPrev.x - 2.0f * candidateX + pNext.x;
        const float d2y = pPrev.y - 2.0f * candidateY + pNext.y;
        const float curv = d2x * d2x + d2y * d2y;
        eCurv[tid] = curv;
        maxCurvShared[tid] = curv;

        const float moveX = candidateX - pCurr.x;
        const float moveY = candidateY - pCurr.y;
        const float eBalloon = -(moveX * nxNorm + moveY * nyNorm) / windowRadius;
        const int pixelX = clampDevice(__float2int_rn(candidateX), 1, cols - 2);
        const int pixelY = clampDevice(__float2int_rn(candidateY), 1, rows - 2);
        const float eImg = -gradMag[pixelY * cols + pixelX];

        __syncthreads();

        // This reduction handles 49 values: the first stride folds indices 32-48
        // into 0-16, then the remaining power-of-two reduction completes the max.
        for (int stride = 32; stride > 0; stride >>= 1)
        {
            if (tid < stride && tid + stride < windowSize)
            {
                maxContShared[tid] = fmaxf(maxContShared[tid], maxContShared[tid + stride]);
                maxCurvShared[tid] = fmaxf(maxCurvShared[tid], maxCurvShared[tid + stride]);
            }
            __syncthreads();
        }

        const float maxCont = fmaxf(ENERGY_EPSILON, maxContShared[0]);
        const float maxCurv = fmaxf(ENERGY_EPSILON, maxCurvShared[0]);
        const float totalEnergy = alpha * (eCont[tid] / maxCont) +
                                  beta * (eCurv[tid] / maxCurv) +
                                  balloonWeight * eBalloon + gamma * eImg;
        bestEnergyShared[tid] = totalEnergy;
        bestIdxShared[tid] = tid;
        __syncthreads();

        for (int stride = 32; stride > 0; stride >>= 1)
        {
            if (tid < stride && tid + stride < windowSize &&
                bestEnergyShared[tid + stride] < bestEnergyShared[tid])
            {
                bestEnergyShared[tid] = bestEnergyShared[tid + stride];
                bestIdxShared[tid] = bestIdxShared[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0)
        {
            const int bestTid = bestIdxShared[0];
            const int bestDy = (bestTid / windowDim) - windowRadius;
            const int bestDx = (bestTid % windowDim) - windowRadius;
            const float2 bestPoint = make_float2(
                static_cast<float>(clampDevice(__float2int_rn(pCurr.x) + bestDx, 1, cols - 2)),
                static_cast<float>(clampDevice(__float2int_rn(pCurr.y) + bestDy, 1, rows - 2)));
            pointsOut[i] = bestPoint;
            if (fabsf(bestPoint.x - pCurr.x) > GEOMETRY_EPSILON ||
                fabsf(bestPoint.y - pCurr.y) > GEOMETRY_EPSILON)
                atomicAdd(pointsMoved, 1);
        }
    }

    __global__ void computeSegmentLengthsKernel(const float2 *points,
                                                float *lengths, int n)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
        {
            const float2 a = points[i];
            const float2 b = points[(i + 1) % n];
            lengths[i] = hypotf(b.x - a.x, b.y - a.y);
        }
    }

    // cumulative[i] is the distance from point 0 to the start of segment i.
    // The exclusive scan is performed by Thrust on the GPU.
    __global__ void resampleContourKernel(const float2 *points,
                                          const float *lengths,
                                          const float *cumulative,
                                          float2 *resampled,
                                          int oldCount, int newCount,
                                          float perimeter)
    {
        const int outIndex = blockIdx.x * blockDim.x + threadIdx.x;
        if (outIndex >= newCount)
            return;

        const float target = perimeter * static_cast<float>(outIndex) / newCount;
        int low = 0;
        int high = oldCount - 1;
        while (low < high)
        {
            const int mid = (low + high) / 2;
            if (cumulative[mid] + lengths[mid] < target)
                low = mid + 1;
            else
                high = mid;
        }

        const int segment = low;
        const float segmentLength = lengths[segment];
        const float t = (segmentLength > ENERGY_EPSILON)
                            ? (target - cumulative[segment]) / segmentLength
                            : 0.0f;
        const float2 a = points[segment];
        const float2 b = points[(segment + 1) % oldCount];
        resampled[outIndex] = make_float2(a.x + t * (b.x - a.x),
                                          a.y + t * (b.y - a.y));
    }

    void resampleContourGPU(float2 **d_pointsInOut, float2 **d_pointsScratch,
                            int &count, int &capacity,
                            float **d_lengths, float **d_cumulative,
                            float spacing)
    {
        computeSegmentLengthsKernel<<<(count + 255) / 256, 256>>>(
            *d_pointsInOut, *d_lengths, count);
        checkCuda(cudaGetLastError(), "computeSegmentLengthsKernel launch");

        thrust::device_ptr<float> lengthsBegin(*d_lengths);
        thrust::device_ptr<float> cumulativeBegin(*d_cumulative);
        thrust::exclusive_scan(lengthsBegin, lengthsBegin + count, cumulativeBegin);
        const float perimeter = thrust::reduce(lengthsBegin, lengthsBegin + count,
                                                0.0f, thrust::plus<float>());
        if (perimeter <= GEOMETRY_EPSILON)
            return;

        const int newCount = std::max(3, static_cast<int>(std::round(perimeter / spacing)));
        const bool growBuffers = newCount > capacity;
        if (growBuffers)
        {
            capacity = std::max(newCount, capacity * 2);
            checkCuda(cudaFree(*d_pointsScratch), "free contour scratch for resize");
            checkCuda(cudaMalloc(d_pointsScratch, capacity * sizeof(float2)),
                      "allocate contour scratch for resize");
        }

        resampleContourKernel<<<(newCount + 255) / 256, 256>>>(
            *d_pointsInOut, *d_lengths, *d_cumulative, *d_pointsScratch,
            count, newCount, perimeter);
        checkCuda(cudaGetLastError(), "resampleContourKernel launch");
        if (growBuffers)
        {
            checkCuda(cudaDeviceSynchronize(), "synchronize contour resampling");
            std::swap(*d_pointsInOut, *d_pointsScratch);
            checkCuda(cudaFree(*d_pointsScratch), "free old contour buffer after resize");
            checkCuda(cudaMalloc(d_pointsScratch, capacity * sizeof(float2)),
                      "allocate replacement contour buffer");
            checkCuda(cudaFree(*d_lengths), "free segment lengths after resize");
            checkCuda(cudaFree(*d_cumulative), "free cumulative lengths after resize");
            checkCuda(cudaMalloc(d_lengths, capacity * sizeof(float)),
                      "allocate segment lengths after resize");
            checkCuda(cudaMalloc(d_cumulative, capacity * sizeof(float)),
                      "allocate cumulative lengths after resize");
        }
        else
        {
            std::swap(*d_pointsInOut, *d_pointsScratch);
        }
        count = newCount;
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

    cv::Mat gray;
    if (image.channels() == 3)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    else if (image.channels() == 1)
    {
        gray = image.clone();
    }
    else
    {
        throw std::invalid_argument(
            "FFT sharpening requires an image with 1, 3, or 4 channels.");
    }

    if (gray.depth() != CV_8U)
    {
        gray.convertTo(gray, CV_8U);
    }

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

void Snake_GPU::run(int maxIterations)
{
    if (!canRun(maxIterations, "Snake_GPU"))
    {
        return;
    }

    // Start timing the setup phase.
    const auto setupStart = std::chrono::high_resolution_clock::now();

    const int cols = m_image.cols;
    const int rows = m_image.rows;

    // Compute the gradient magnitude of the image for external energy.
    float *d_gradMag = computeGradientMagnitudeGPU(
        m_image, m_gaussianSigma);

    // Allocate GPU buffers for the contour and evolution state.
    float2 *d_pointsA = nullptr;
    float2 *d_pointsB = nullptr;
    float2 *d_centroid = nullptr;
    float *d_lengths = nullptr;
    float *d_cumulative = nullptr;
    int *d_pointsMoved = nullptr;

    int count = static_cast<int>(m_snakePoints.size());
    int capacity = std::max(count * 2, 2048);
    checkCuda(cudaMalloc(&d_pointsA, capacity * sizeof(float2)), "cudaMalloc d_pointsA");
    checkCuda(cudaMalloc(&d_pointsB, capacity * sizeof(float2)), "cudaMalloc d_pointsB");
    checkCuda(cudaMalloc(&d_centroid, sizeof(float2)), "cudaMalloc d_centroid");
    checkCuda(cudaMalloc(&d_lengths, capacity * sizeof(float)), "cudaMalloc d_lengths");
    checkCuda(cudaMalloc(&d_cumulative, capacity * sizeof(float)), "cudaMalloc d_cumulative");
    checkCuda(cudaMalloc(&d_pointsMoved, sizeof(int)), "cudaMalloc d_pointsMoved");

    // Convert the initial snake points to floating-point for GPU evolution.
    std::vector<float2> hostPoints(count);
    for (int i = 0; i < count; ++i)
        hostPoints[i] = make_float2(static_cast<float>(m_snakePoints[i].x),
                                    static_cast<float>(m_snakePoints[i].y));
    checkCuda(cudaMemcpy(d_pointsA, hostPoints.data(), count * sizeof(float2),
                         cudaMemcpyHostToDevice), "copy initial contour to GPU");

    float2 *d_pointsIn = d_pointsA;
    float2 *d_pointsOut = d_pointsB;

    const auto evolutionStart = std::chrono::high_resolution_clock::now();

    cudaEvent_t evolutionStartEvent;
    cudaEvent_t evolutionStopEvent;
    checkCuda(cudaEventCreate(&evolutionStartEvent), "create evolution start event");
    checkCuda(cudaEventCreate(&evolutionStopEvent), "create evolution stop event");

    const int windowSize =
        (2 * m_windowRadius + 1) * (2 * m_windowRadius + 1);

    // Warm up the CUDA context and kernels without changing the initial contour.
    checkCuda(cudaMemset(d_pointsMoved, 0, sizeof(int)), "reset warmup pointsMoved");
    computeCentroidKernel<<<1, 1>>>(d_pointsIn, count, d_centroid);
    updateSnakeKernel<<<count, windowSize>>>(
        d_pointsIn, d_pointsOut, d_gradMag, d_centroid,
        count, cols, rows,
        static_cast<float>(m_alpha), static_cast<float>(m_beta),
        static_cast<float>(m_gamma), static_cast<float>(m_balloonWeight),
        m_windowRadius, windowSize, d_pointsMoved);
    checkCuda(cudaDeviceSynchronize(), "warmup GPU kernels");
    std::swap(d_pointsIn, d_pointsOut);
    std::swap(d_pointsIn, d_pointsOut);

    checkCuda(cudaEventRecord(evolutionStartEvent), "record evolution start");

    // Main iterative evolution loop.
    for (int iter = 0; iter < maxIterations; ++iter)
    {
        // Resample the contour every RESAMPLE_INTERVAL iterations if it has enough points.
        if (iter > 0 && iter % m_resampleInterval == 0 &&
            count > RESAMPLE_POINT_THRESHOLD)
        {
            resampleContourGPU(&d_pointsIn, &d_pointsOut, count, capacity,
                               &d_lengths, &d_cumulative, m_resampleSpacing);
        }
        // Compute the centroid of the current contour points.
        computeCentroidKernel<<<1, 1>>>(d_pointsIn, count, d_centroid);
        checkCuda(cudaGetLastError(), "computeCentroidKernel launch");
        checkCuda(cudaMemset(d_pointsMoved, 0, sizeof(int)), "reset pointsMoved");
        // Update the contour points based on energy minimization.
        updateSnakeKernel<<<count, windowSize>>>(
            d_pointsIn, d_pointsOut, d_gradMag, d_centroid,
            count, cols, rows,
            static_cast<float>(m_alpha), static_cast<float>(m_beta),
            static_cast<float>(m_gamma), static_cast<float>(m_balloonWeight),
            m_windowRadius, windowSize, d_pointsMoved);
        checkCuda(cudaGetLastError(), "updateSnakeKernel launch");

        std::swap(d_pointsIn, d_pointsOut);

        const bool reportIteration =
            ((iter + 1) % m_resampleInterval == 0) ||
            (iter == maxIterations - 1);
        if (reportIteration)
        {
            int pointsMoved = 0;
            checkCuda(cudaMemcpy(&pointsMoved, d_pointsMoved, sizeof(int),
                                 cudaMemcpyDeviceToHost), "copy pointsMoved");

            hostPoints.resize(count);
            checkCuda(cudaMemcpy(hostPoints.data(), d_pointsIn,
                                 count * sizeof(float2), cudaMemcpyDeviceToHost),
                       "copy contour for visualization");
            m_snakePoints.resize(count);
            for (int i = 0; i < count; ++i)
                m_snakePoints[i] = cv::Point(cvRound(hostPoints[i].x),
                                             cvRound(hostPoints[i].y));

            visualizeProgress(m_snakePoints, iter + 1);
            // Report progress and check for convergence.
            if (pointsMoved < std::max(1, count / 50))
            {
                std::cout << "Snake converged at iteration " << (iter + 1) << ".\n";
                break;
            }
        }
    }

    checkCuda(cudaEventRecord(evolutionStopEvent), "record evolution stop");
    checkCuda(cudaEventSynchronize(evolutionStopEvent), "synchronize evolution stop");
    float evolutionKernelTime = 0.0f;
    checkCuda(cudaEventElapsedTime(
                  &evolutionKernelTime, evolutionStartEvent, evolutionStopEvent),
              "measure evolution elapsed time");

    // Ensure the returned contour reflects the final GPU state, including any
    // iterations after the last scheduled visualization point.
    hostPoints.resize(count);
    checkCuda(cudaMemcpy(hostPoints.data(), d_pointsIn, count * sizeof(float2),
                         cudaMemcpyDeviceToHost), "copy final contour");
    m_snakePoints.resize(count);
    for (int i = 0; i < count; ++i)
        m_snakePoints[i] = cv::Point(cvRound(hostPoints[i].x),
                                     cvRound(hostPoints[i].y));

    // Release GPU buffers used by the active contour evolution.
    checkCuda(cudaFree(d_gradMag), "cudaFree d_gradMag");
    // Resampling may replace either allocation; release the current owners.
    checkCuda(cudaFree(d_pointsIn), "cudaFree d_pointsIn");
    checkCuda(cudaFree(d_pointsOut), "cudaFree d_pointsOut");
    checkCuda(cudaFree(d_centroid), "cudaFree d_centroid");
    checkCuda(cudaFree(d_lengths), "cudaFree d_lengths");
    checkCuda(cudaFree(d_cumulative), "cudaFree d_cumulative");
    checkCuda(cudaFree(d_pointsMoved), "cudaFree d_pointsMoved");

    checkCuda(cudaDeviceSynchronize(), "final GPU synchronization");

    // End timing the evolution and setup phases.
    const auto finishedTime = std::chrono::high_resolution_clock::now();
    const double setupTime = std::chrono::duration<double, std::milli>(
        evolutionStart - setupStart).count();
    const double totalActiveTime = std::chrono::duration<double, std::milli>(
        finishedTime - setupStart).count();

    checkCuda(cudaEventDestroy(evolutionStartEvent), "destroy evolution start event");
    checkCuda(cudaEventDestroy(evolutionStopEvent), "destroy evolution stop event");

    std::cout << "GPU setup time: " << setupTime << " ms\n";
    std::cout << "GPU evolution kernel time: "
              << evolutionKernelTime << " ms\n";
    std::cout << "GPU total active time: "
              << totalActiveTime << " ms\n";

    std::cout << "Finished Active Contour.\n";
}
