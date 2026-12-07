#pragma once

#include <cuda_runtime.h>
#include <cufft.h>

#include <climits>
#include <cmath>
#include <cstddef>

namespace FFTSharpening
{
    struct SharpenSpectrum
    {
        cufftComplex *spectrum;
        int width;
        int height;
        int spectrumWidth;
        float frequencySigma;
        float sharpenStrength;

        __device__ void operator()(int index) const
        {
            const int x = index % spectrumWidth;
            const int y = index / spectrumWidth;
            const int distanceY = (y < height - y) ? y : height - y;
            const float fx = static_cast<float>(x) / width;
            const float fy = static_cast<float>(distanceY) / height;
            const float radiusSquared = fx * fx + fy * fy;
            const float highPass = 1.0f - expf(
                -radiusSquared /
                (2.0f * frequencySigma * frequencySigma));
            const float weight = 1.0f + sharpenStrength * highPass;
            spectrum[index].x *= weight;
            spectrum[index].y *= weight;
        }
    };

    struct FFTResources
    {
        cufftComplex *spectrum = nullptr;
        cufftHandle forwardPlan = 0;
        cufftHandle inversePlan = 0;
        bool forwardCreated = false;
        bool inverseCreated = false;

        ~FFTResources()
        {
            if (forwardCreated)
                cufftDestroy(forwardPlan);
            if (inverseCreated)
                cufftDestroy(inversePlan);
            if (spectrum)
                cudaFree(spectrum);
        }
    };

    __global__ void sharpenSpectrumKernel(SharpenSpectrum sharpening,
                                          int spectrumValues)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < spectrumValues)
            sharpening(index);
    }

    // Applies the module 9 frequency-domain sharpening filter to device buffers.
    inline bool execute(float *input, float *output, int width, int height,
                        float frequencySigma, float sharpenStrength)
    {
        if (!input || !output || width <= 0 || height <= 0 ||
            width > INT_MAX / height ||
            !std::isfinite(frequencySigma) || frequencySigma <= 0.0f ||
            !std::isfinite(sharpenStrength) || sharpenStrength < 0.0f)
        {
            return false;
        }

        const int spectrumWidth = width / 2 + 1;
        if (spectrumWidth > INT_MAX / height)
            return false;

        const int spectrumValues = spectrumWidth * height;
        FFTResources resources;
        if (cudaMalloc(reinterpret_cast<void **>(&resources.spectrum),
                       static_cast<size_t>(spectrumValues) *
                           sizeof(cufftComplex)) != cudaSuccess)
        {
            return false;
        }

        if (cufftPlan2d(&resources.forwardPlan, height, width,
                        CUFFT_R2C) != CUFFT_SUCCESS)
        {
            return false;
        }
        resources.forwardCreated = true;

        if (cufftPlan2d(&resources.inversePlan, height, width,
                        CUFFT_C2R) != CUFFT_SUCCESS)
        {
            return false;
        }
        resources.inverseCreated = true;

        if (cufftExecR2C(resources.forwardPlan, input,
                         resources.spectrum) != CUFFT_SUCCESS)
        {
            return false;
        }

        const SharpenSpectrum sharpening{
            resources.spectrum, width, height, spectrumWidth,
            frequencySigma, sharpenStrength};
        sharpenSpectrumKernel<<<(spectrumValues - 1) / 256 + 1, 256>>>(
            sharpening, spectrumValues);
        if (cudaGetLastError() != cudaSuccess)
            return false;

        if (cufftExecC2R(resources.inversePlan, resources.spectrum,
                         output) != CUFFT_SUCCESS)
        {
            return false;
        }

        return cudaDeviceSynchronize() == cudaSuccess;
    }
}
