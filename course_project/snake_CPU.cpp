#include "snake_CPU.hpp"
#include "snake_constants.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <chrono>
namespace {
    using namespace SnakeConstants;

    // Computes the gradient magnitude from an 8-bit grayscale image.
    cv::Mat computeGradientMagnitude(const cv::Mat &gray, float *weights)
    {
        // Apply Gaussian smoothing using separable filters
        cv::Mat grayFloat;
        gray.convertTo(grayFloat, CV_32F);
        cv::Mat gaussianKernel(1, GAUSSIAN_SIZE, CV_32F, weights);
        cv::Mat blurred;
        cv::sepFilter2D(grayFloat, blurred, CV_32F,
                        gaussianKernel, gaussianKernel.t(),
                        cv::Point(-1, -1), 0.0, cv::BORDER_REPLICATE);
        // Compute the gradients in x and y directions using Sobel operator
        cv::Mat gradX, gradY, magnitude;
        cv::Sobel(blurred, gradX, CV_32F, 1, 0, 3,
                  1.0, 0.0, cv::BORDER_REPLICATE);
        cv::Sobel(blurred, gradY, CV_32F, 0, 1, 3,
                  1.0, 0.0, cv::BORDER_REPLICATE);
        cv::magnitude(gradX, gradY, magnitude);
        // Normalize the gradient magnitude to the range [0, 1]
        double minValue = 0.0;
        double maxValue = 0.0;
        cv::minMaxLoc(magnitude, &minValue, &maxValue);
        if (maxValue > ENERGY_EPSILON)
        {
            magnitude /= static_cast<float>(maxValue);
        }
        else
        {
            magnitude.setTo(0.0f);
        }

        return magnitude;
    }

}

Snake_CPU::Snake_CPU(double alpha, double beta, double gamma,
                     double balloonWeight, int windowRadius,
                     int resampleInterval, float resampleSpacing,
                     float initialResampleSpacing, float gaussianSigma)
    : Snake_Base(alpha, beta, gamma, balloonWeight, windowRadius,
                 resampleInterval, resampleSpacing,
                 initialResampleSpacing, gaussianSigma) {}

void Snake_CPU::run(int maxIterations, float meanMovementThreshold,
                    float maxMovementThreshold, int stableChecksRequired) {
    if (!canRun(maxIterations, "Snake_CPU", meanMovementThreshold,
                maxMovementThreshold, stableChecksRequired))
    {
        return;
    }
    // Start timing the setup phase
    const auto setupStart = std::chrono::high_resolution_clock::now();
    // Compute the gradient magnitude of the image for external energy
    const int cols = m_image.cols;
    const int rows = m_image.rows;
    const cv::Mat gray = convertToGray8(m_image);
    float gaussianWeights[GAUSSIAN_SIZE];
    buildGaussianKernel(m_gaussianSigma, gaussianWeights);
    const cv::Mat gradMag = computeGradientMagnitude(gray, gaussianWeights);

    // Convert the initial snake points to floating-point for evolution
    std::vector<cv::Point2f> pointsIn = convertToFloatPoints(m_snakePoints);
    std::vector<cv::Point2f> pointsOut(pointsIn.size());
    const auto contourUpdateStart = std::chrono::high_resolution_clock::now();
    double visualizationTime = 0.0;
    int stableChecks = 0;
    // Main iterative evolution loop
    for (int iter = 0; iter < maxIterations; ++iter)
    {
        bool resampled = false;
        if (iter > 0 && iter % m_resampleInterval == 0 &&
            pointsIn.size() > RESAMPLE_POINT_THRESHOLD)
        {
            pointsIn = resampleClosedContour(pointsIn, m_resampleSpacing);
            pointsOut.resize(pointsIn.size());
            resampled = true;
        }

        const int n = static_cast<int>(pointsIn.size());
        if (n < SnakeConstants::MIN_CONTOUR_POINTS)
        {
            break;
        }

        // Compute the centroid of the current contour for balloon force direction
        cv::Point2f centroid(0.0f, 0.0f);
        for (const cv::Point2f &point : pointsIn)
        {
            centroid.x += point.x;
            centroid.y += point.y;
        }
        centroid.x /= static_cast<float>(n);
        centroid.y /= static_cast<float>(n);

        float totalMovement = 0.0f;
        float maxMovement = 0.0f;

        // Iterate over each point in the contour to compute energy and update positions
        for (int i = 0; i < n; ++i)
        {
            // Determine the previous and next points in the closed contour
            const int prev = (i - 1 + n) % n;
            const int next = (i + 1) % n;
            const cv::Point2f pPrev = pointsIn[prev];
            const cv::Point2f pCurr = pointsIn[i];
            const cv::Point2f pNext = pointsIn[next];
            // Compute the tangent vector and its length for normal direction
            const float tx = pNext.x - pPrev.x;
            const float ty = pNext.y - pPrev.y;
            const float tangentLength = std::hypot(tx, ty);
            float nxNorm = 0.0f;
            float nyNorm = 0.0f;
            // Compute the outward normal vector based on the tangent
            if (tangentLength > ENERGY_EPSILON)
            {
                nxNorm = -ty / tangentLength;
                nyNorm = tx / tangentLength;
                const float toCenterX = centroid.x - pCurr.x;
                const float toCenterY = centroid.y - pCurr.y;
                if (nxNorm * toCenterX + nyNorm * toCenterY < 0.0f)
                {
                    nxNorm = -nxNorm;
                    nyNorm = -nyNorm;
                }
            }
            // Arrays to hold energy values for the local search window
            const int windowSize =
                (2 * m_windowRadius + 1) * (2 * m_windowRadius + 1);
            std::vector<float> eCont(windowSize);
            std::vector<float> eCurv(windowSize);
            std::vector<float> eBalloon(windowSize);
            std::vector<float> eImg(windowSize);
            std::vector<cv::Point> candidates(windowSize);
            float maxCont = ENERGY_EPSILON;
            float maxCurv = ENERGY_EPSILON;

            int idx = 0;
            // Evaluate energy for each candidate point in the local search window
            for (int dy = -m_windowRadius; dy <= m_windowRadius; ++dy)
            {
                for (int dx = -m_windowRadius; dx <= m_windowRadius; ++dx)
                {
                    // Clamp candidate coordinates to stay within image bounds
                    const int baseX = cvRound(pCurr.x);
                    const int baseY = cvRound(pCurr.y);
                    const int nx = std::clamp(baseX + dx, 1, cols - 2);
                    const int ny = std::clamp(baseY + dy, 1, rows - 2);
                    candidates[idx] = cv::Point(nx, ny);
                    // Compute continuity energy based on distances to previous and next points
                    const float distPrevX = nx - pPrev.x;
                    const float distPrevY = ny - pPrev.y;
                    const float distNextX = pNext.x - nx;
                    const float distNextY = pNext.y - ny;
                    const float cont = distPrevX * distPrevX +
                                       distPrevY * distPrevY +
                                       distNextX * distNextX +
                                       distNextY * distNextY;
                    eCont[idx] = cont;
                    maxCont = std::max(maxCont, cont);
                    // Compute curvature energy based on second derivative approximation
                    const float d2x = pPrev.x - 2.0f * nx + pNext.x;
                    const float d2y = pPrev.y - 2.0f * ny + pNext.y;
                    const float curv = d2x * d2x + d2y * d2y;
                    eCurv[idx] = curv;
                    maxCurv = std::max(maxCurv, curv);
                    // Compute balloon and image energies
                    const float moveX = nx - pCurr.x;
                    const float moveY = ny - pCurr.y;
                    eBalloon[idx] =
                        -(moveX * nxNorm + moveY * nyNorm) / m_windowRadius;
                    eImg[idx] = -gradMag.at<float>(ny, nx);
                    ++idx;
                }
            }
            // Find the candidate point with the minimum total energy
            float bestEnergy = std::numeric_limits<float>::max();
            cv::Point2f bestPoint = pCurr;
            for (int k = 0; k < windowSize; ++k)
            {
                // Normalize continuity and curvature energies to [0, 1] range
                const float normCont = eCont[k] / maxCont;
                const float normCurv = eCurv[k] / maxCurv;
                const float totalEnergy =
                    static_cast<float>(m_alpha) * normCont +
                    static_cast<float>(m_beta) * normCurv +
                    static_cast<float>(m_balloonWeight) * eBalloon[k] +
                    static_cast<float>(m_gamma) * eImg[k];
                // Update the best point if a lower energy is found
                if (totalEnergy < bestEnergy)
                {
                    bestEnergy = totalEnergy;
                    bestPoint = cv::Point2f(
                        static_cast<float>(candidates[k].x),
                        static_cast<float>(candidates[k].y));
                }
            }
            // Update the output point and accumulate its displacement.
            pointsOut[i] = bestPoint;
            const int movementX = cvRound(bestPoint.x) - cvRound(pCurr.x);
            const int movementY = cvRound(bestPoint.y) - cvRound(pCurr.y);
            const float movement = std::hypot(
                static_cast<float>(movementX), static_cast<float>(movementY));
            totalMovement += movement;
            maxMovement = std::max(maxMovement, movement);
        }

        pointsIn.swap(pointsOut);

        if (resampled)
        {
            stableChecks = 0;
        }

        const float meanMovement = totalMovement / n;
        const bool movementStable =
            meanMovement <= meanMovementThreshold &&
            maxMovement <= maxMovementThreshold;
        stableChecks = movementStable ? stableChecks + 1 : 0;
        const bool converged = stableChecks >= stableChecksRequired;

        // Check convergence each iteration; visualize and report at checkpoints.
        const bool reportIteration =
            ((iter + 1) % m_resampleInterval == 0) ||
            (iter == maxIterations - 1);
        if (reportIteration || converged)
        {
            const auto visualizationStart =
                std::chrono::high_resolution_clock::now();
            visualizeProgress(pointsIn, iter + 1);
            visualizationTime += std::chrono::duration<double, std::milli>(
                std::chrono::high_resolution_clock::now() -
                visualizationStart).count();
            std::cout << std::fixed << std::setprecision(4)
                      << "CPU iteration " << (iter + 1)
                      << ": mean movement=" << meanMovement
                      << " px, max movement=" << maxMovement
                      << " px, stable checks=" << stableChecks << "/"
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

    // Convert the final floating-point contour back to integer pixel coordinates
    m_snakePoints = convertToIntegerPoints(pointsIn);
    // End timing the evolution phase
    const auto contourUpdateEnd = std::chrono::high_resolution_clock::now();
    const double setupTime = std::chrono::duration<double, std::milli>(
        contourUpdateStart - setupStart).count();
    const double contourUpdateWallTime = std::chrono::duration<double, std::milli>(
        contourUpdateEnd - contourUpdateStart).count();

    std::cout << "CPU setup time: " << setupTime << " ms\n";
    std::cout << "CPU contour update time: "
              << std::max(0.0, contourUpdateWallTime - visualizationTime)
              << " ms\n";
    std::cout << "CPU visualization time: "
              << visualizationTime << " ms\n";
    std::cout << "CPU total active time: "
              << setupTime + contourUpdateWallTime << " ms\n";

    std::cout << "Finished Active Contour.\n";
}
