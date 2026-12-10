#pragma once

#include <opencv2/core.hpp>
#include "snake_base.hpp"
#include <vector>

/**
 * @class Snake_GPU
 * @brief GPU-based (CUDA) implementation of an Active Contour (Snake) segmentation model.
 *
 * Evolves control points over a target image by minimizing an energy functional
 * composed of elasticity, rigidity, balloon force, and image gradients/edges.
 */
class Snake_GPU : public Snake_Base
{
public:
    /**
     * @brief Constructs a new Snake_GPU with specified energy weights
     * 
     * @param alpha Elasticity weight 
     * @param beta  Rigidity weight 
     * @param gamma External energy weight
     * @param balloonWeight Balloon force weight
     * @param windowRadius Radius of the local search window for candidate points
     * @param resampleInterval Number of iterations between contour resampling
     * @param resampleSpacing Spacing between points after resampling
     * @param initialResampleSpacing Spacing for initial resampling of user-defined contour
     * @param gaussianSigma Standard deviation for Gaussian smoothing of the image gradient
     */
    Snake_GPU(double alpha = SnakeConstants::DEFAULT_ALPHA,
              double beta = SnakeConstants::DEFAULT_BETA,
              double gamma = SnakeConstants::DEFAULT_GAMMA,
              double balloonWeight = SnakeConstants::BALLOON_WEIGHT,
              int windowRadius = SnakeConstants::WINDOW_RADIUS,
              int resampleInterval = SnakeConstants::RESAMPLE_INTERVAL,
              float resampleSpacing = SnakeConstants::RESAMPLE_SPACING,
              float initialResampleSpacing = SnakeConstants::INITIAL_RESAMPLE_SPACING,
              float gaussianSigma = SnakeConstants::GAUSSIAN_SIGMA);

    /**
     * @brief Sharpens an image using the module 9 cuFFT frequency filter.
     *
     * @param image Input image
     * @param frequencySigma Frequency range affected by the high-pass filter
     * @param sharpenStrength Intensity of the sharpening effect
     * @return Sharpened image in BGR format
     */
    static cv::Mat sharpenImageFFT(const cv::Mat &image,
                                   float frequencySigma,
                                   float sharpenStrength);

    /**
     * @brief Executes the iterative energy minimization loop to deform the contour toward object boundaries
     * 
     * @param maxIterations Max number of optimization steps before stopping
     * @param meanMovementThreshold Maximum mean rounded-pixel movement
     * @param maxMovementThreshold Maximum rounded-pixel movement of any point
     * @param stableChecksRequired Consecutive stable iterations required
     */
    void run(
        int maxIterations = SnakeConstants::DEFAULT_MAX_ITERATIONS,
        float meanMovementThreshold =
            SnakeConstants::CONVERGENCE_MEAN_MOVEMENT_THRESHOLD,
        float maxMovementThreshold =
            SnakeConstants::CONVERGENCE_MAX_MOVEMENT_THRESHOLD,
        int stableChecksRequired =
            SnakeConstants::CONVERGENCE_STABLE_CHECKS) override;
};
