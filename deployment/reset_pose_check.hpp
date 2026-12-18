#pragma once

#include <cmath>
#include <string>
#include <vector>

// Startup interlock only. Never alter encoder zero or the policy reference.
inline std::string reset_pose_error(const std::vector<float>& measured,
                                    const std::vector<double>& reference) {
    constexpr double tolerance = 0.15;
    if (measured.size() != 23 || reference.size() != measured.size())
        return "Incomplete joint feedback";
    double peak = 0;
    size_t joint = 0;
    for (size_t i = 0; i < measured.size(); ++i) {
        const double delta = std::abs(measured[i] - reference[i]);
        if (!std::isfinite(delta)) return "Invalid feedback at joint " + std::to_string(i + 1);
        if (delta > peak) {
            peak = delta;
            joint = i;
        }
    }
    if (peak <= tolerance) return {};
    return "Reset pose mismatch: joint " + std::to_string(joint + 1) +
        ", measured=" + std::to_string(measured[joint]) +
        ", reference=" + std::to_string(reference[joint]) +
        ", difference=" + std::to_string(peak) + " rad (limit 0.15)";
}
