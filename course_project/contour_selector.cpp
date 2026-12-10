#include "contour_selector.hpp"
#include <iostream>
#include "snake_constants.hpp"
#include <algorithm>
#include <iomanip>
#include <sstream>
//
ContourSelector::ContourSelector(const std::string& windowName) 
    : m_windowName(windowName) {}

void ContourSelector::redrawCanvas()
{
    cv::Mat contourImage = m_originalImage.clone();
    // Draw lines between points
    if (m_controlPoints.size() > 1)
    {
        // Draw lines between consecutive points
        for (size_t i = 0; i < m_controlPoints.size() - 1; ++i)
        {
            cv::line(contourImage, m_controlPoints[i], m_controlPoints[i + 1], cv::Scalar(0, 255, 0), 2);
        }
        // If the contour is closed, draw a line connecting the last point to the first
        if (m_isClosed)
        {
            cv::line(contourImage, m_controlPoints.back(), m_controlPoints.front(), cv::Scalar(0, 255, 0), 2);
        }
    }
    // Draw points
    for (const auto& pt : m_controlPoints)
    {
        cv::circle(contourImage, pt, 4, cv::Scalar(0, 0, 255), -1);
    }

    const int buttonBarHeight = 64;
    m_displayImage = cv::Mat(
        contourImage.rows + buttonBarHeight, contourImage.cols,
        contourImage.type(), cv::Scalar::all(32));
    contourImage.copyTo(m_displayImage(
        cv::Rect(0, 0, contourImage.cols, contourImage.rows)));
    if (m_options)
    {
        std::ostringstream settings;
        settings << std::fixed << std::setprecision(2)
                 << "Alpha: " << m_options->alpha
                 << "  Beta: " << m_options->beta
                 << "  Gamma: " << m_options->gamma
                 << "  Balloon: " << m_options->balloonWeight
                 << "  Radius: " << m_options->windowRadius
                 << "  Iterations: " << m_options->maxIterations;
        cv::putText(m_displayImage, settings.str(), cv::Point(12, 28),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);
        std::ostringstream spacing;
        spacing << std::fixed << std::setprecision(1)
                << "Initial spacing: "
                << m_options->initialResampleSpacing << " px";
        cv::putText(m_displayImage, spacing.str(), cv::Point(12, 54),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);
        std::ostringstream convergence;
        convergence << std::fixed << std::setprecision(3)
                    << "Convergence mean: "
                    << m_options->convergenceMeanMovementThreshold
                    << " px, max: "
                    << m_options->convergenceMaxMovementThreshold
                    << " px, stable checks: "
                    << m_options->convergenceStableChecks;
        cv::putText(m_displayImage, convergence.str(), cv::Point(12, 80),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6,
                    cv::Scalar(0, 255, 255), 2);
    }

    const cv::Scalar buttonColor =
        m_controlPoints.size() >= SnakeConstants::MIN_CONTOUR_POINTS
            ? cv::Scalar(50, 120, 50)
            : cv::Scalar(80, 80, 80);
    cv::rectangle(m_displayImage,
                  cv::Point(0, contourImage.rows),
                  cv::Point(contourImage.cols - 1,
                            m_displayImage.rows - 1),
                  buttonColor, cv::FILLED);
    const std::string runLabel = "Run Snake";
    int baseline = 0;
    const cv::Size runText = cv::getTextSize(
        runLabel, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
    cv::putText(m_displayImage, runLabel,
                cv::Point(std::max(0, (contourImage.cols - runText.width) / 2),
                          contourImage.rows +
                              (buttonBarHeight + runText.height) / 2),
                cv::FONT_HERSHEY_SIMPLEX, 0.7,
                cv::Scalar(255, 255, 255), 2);
    // Show updated image
    cv::imshow(m_windowName, m_displayImage);
}

void ContourSelector::onMouse(int event, int x, int y, int flags, void* userData)
{
    ContourSelector* self = static_cast<ContourSelector*>(userData);
    if (event == cv::EVENT_LBUTTONDOWN)
    {
        if (y >= self->m_originalImage.rows)
        {
            self->m_runRequested = true;
        }
        else if (!self->m_isClosed && x >= 0 && y >= 0 &&
                 x < self->m_originalImage.cols)
        {
            self->m_controlPoints.emplace_back(x, y);
            self->redrawCanvas();
        }
    }
}

bool ContourSelector::selectPoints(const cv::Mat& image,
                                   std::vector<cv::Point>& outPoints,
                                   SnakeOptions& options)
{
    m_originalImage = image.clone();
    m_controlPoints = outPoints;
    m_isClosed = !m_controlPoints.empty();
    m_runRequested = false;
    m_options = &options;

    int alphaPosition = std::clamp(cvRound(options.alpha * 100.0), 0, 1000);
    int betaPosition = std::clamp(cvRound(options.beta * 100.0), 0, 1000);
    int gammaPosition = std::clamp(cvRound(options.gamma * 100.0), 0, 1000);
    int balloonPosition =
        std::clamp(cvRound(options.balloonWeight * 100.0) + 500, 0, 1000);
    int radiusPosition = std::clamp(options.windowRadius, 1, 3);
    int iterationsPosition = std::clamp(options.maxIterations, 1, 20000);
    const float sliderInitialSpacing =
        std::clamp(options.initialResampleSpacing, 0.1f, 50.0f);
    int initialSpacingTenths = cvRound(sliderInitialSpacing * 10.0f);
    int meanMovementPosition =
        std::clamp(cvRound(options.convergenceMeanMovementThreshold * 1000.0f),
                   0, 1000);
    int maxMovementTenths =
        std::clamp(cvRound(options.convergenceMaxMovementThreshold * 10.0f),
                   0, 50);
    int stableChecksPosition =
        std::clamp(options.convergenceStableChecks, 1, 50);
    int previousAlphaPosition = alphaPosition;
    int previousBetaPosition = betaPosition;
    int previousGammaPosition = gammaPosition;
    int previousBalloonPosition = balloonPosition;
    int previousRadiusPosition = radiusPosition;
    int previousIterationsPosition = iterationsPosition;
    int previousInitialSpacingTenths = initialSpacingTenths;
    int previousMeanMovementPosition = meanMovementPosition;
    int previousMaxMovementTenths = maxMovementTenths;
    int previousStableChecksPosition = stableChecksPosition;

    // Set up OpenCV window and mouse callback
    cv::namedWindow(m_windowName, cv::WINDOW_AUTOSIZE);
    cv::createTrackbar("Alpha x0.01 (0-10)", m_windowName,
                       &alphaPosition, 1000);
    cv::createTrackbar("Beta x0.01 (0-10)", m_windowName,
                       &betaPosition, 1000);
    cv::createTrackbar("Gamma x0.01 (0-10)", m_windowName,
                       &gammaPosition, 1000);
    cv::createTrackbar("Balloon x0.01 (-5 to 5; offset 500)", m_windowName,
                       &balloonPosition, 1000);
    cv::createTrackbar("Window radius (1-3)", m_windowName,
                       &radiusPosition, 3);
    cv::createTrackbar("Iterations (1-20000)", m_windowName,
                       &iterationsPosition, 20000);
    cv::createTrackbar("Initial spacing x0.1 (0.1-50 px)", m_windowName,
                       &initialSpacingTenths, 500);
    cv::createTrackbar("Mean move x0.001 (0-1 px)", m_windowName,
                       &meanMovementPosition, 1000);
    cv::createTrackbar("Max move x0.1 (0-5 px)", m_windowName,
                       &maxMovementTenths, 50);
    cv::createTrackbar("Stable checks (1-50)", m_windowName,
                       &stableChecksPosition, 50);
    cv::setMouseCallback(m_windowName, onMouse, this);
    redrawCanvas();
    // Display controls
    std::cout << "\n--- Controls ---\n"
              << "Left Click  : Add contour control point\n"
              << "'c' key     : Close the contour loop\n"
              << "Run Snake button: Start with the selected points and settings\n"
              << "'Enter'     : Start with the selected points and settings\n"
              << "'Esc'       : Exit\n\n";

    while (true)
    {
        int key = cv::waitKey(20);
        bool optionsChanged = false;

        if (alphaPosition != previousAlphaPosition)
        {
            options.alpha = alphaPosition / 100.0;
            previousAlphaPosition = alphaPosition;
            optionsChanged = true;
        }
        if (betaPosition != previousBetaPosition)
        {
            options.beta = betaPosition / 100.0;
            previousBetaPosition = betaPosition;
            optionsChanged = true;
        }
        if (gammaPosition != previousGammaPosition)
        {
            options.gamma = gammaPosition / 100.0;
            previousGammaPosition = gammaPosition;
            optionsChanged = true;
        }
        if (balloonPosition != previousBalloonPosition)
        {
            options.balloonWeight = (balloonPosition - 500) / 100.0;
            previousBalloonPosition = balloonPosition;
            optionsChanged = true;
        }
        if (radiusPosition != previousRadiusPosition)
        {
            radiusPosition = std::max(1, radiusPosition);
            options.windowRadius = radiusPosition;
            previousRadiusPosition = radiusPosition;
            optionsChanged = true;
        }
        if (iterationsPosition != previousIterationsPosition)
        {
            options.maxIterations = std::max(1, iterationsPosition);
            previousIterationsPosition = iterationsPosition;
            optionsChanged = true;
        }
        if (initialSpacingTenths != previousInitialSpacingTenths)
        {
            initialSpacingTenths = std::max(1, initialSpacingTenths);
            options.initialResampleSpacing =
                initialSpacingTenths / 10.0f;
            previousInitialSpacingTenths = initialSpacingTenths;
            optionsChanged = true;
        }
        if (meanMovementPosition != previousMeanMovementPosition)
        {
            options.convergenceMeanMovementThreshold =
                meanMovementPosition / 1000.0f;
            previousMeanMovementPosition = meanMovementPosition;
            optionsChanged = true;
        }
        if (maxMovementTenths != previousMaxMovementTenths)
        {
            options.convergenceMaxMovementThreshold =
                maxMovementTenths / 10.0f;
            previousMaxMovementTenths = maxMovementTenths;
            optionsChanged = true;
        }
        if (stableChecksPosition != previousStableChecksPosition)
        {
            stableChecksPosition = std::max(1, stableChecksPosition);
            options.convergenceStableChecks = stableChecksPosition;
            previousStableChecksPosition = stableChecksPosition;
            optionsChanged = true;
        }
        if (optionsChanged)
        {
            redrawCanvas();
        }

        if (key == 27)
        { // ESC
            cv::destroyWindow(m_windowName);
            m_options = nullptr;
            return false;
        } 
        else if (key == 'c' || key == 'C')
        { // Close contour
            if (m_controlPoints.size() >= SnakeConstants::MIN_CONTOUR_POINTS)
            {
                m_isClosed = true;
                redrawCanvas();
            }
            else
            {
                std::cout << "Need at least "
                          << SnakeConstants::MIN_CONTOUR_POINTS
                          << " points to close a contour.\n";
            }
        } 
        else if (m_runRequested || key == 13 || key == 10)
        { // ENTER
            m_runRequested = false;
            if (m_controlPoints.size() < SnakeConstants::MIN_CONTOUR_POINTS)
            {
                std::cout << "Please select at least "
                          << SnakeConstants::MIN_CONTOUR_POINTS
                          << " points before proceeding.\n";
            }
            else
            {
                m_isClosed = true;
                redrawCanvas();
                outPoints = m_controlPoints;
                cv::destroyWindow(m_windowName);
                m_options = nullptr;
                return true;
            }
        }
    }
}
