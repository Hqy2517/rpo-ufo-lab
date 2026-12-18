#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

class JoyWalk {
    using Clock = std::chrono::steady_clock;
    using Command = std::array<float, 3>;
    Clock::time_point received{};
    Command command{}, filtered{};
    bool armed = false;
    int settle = 0;
    float mix = 0;
    // Official policy order mapped to the training environment's joint order.
    static constexpr int order[23] = {0,6,12,1,7,13,18,2,8,14,19,3,9,15,20,4,10,16,21,5,11,17,22};

    static float axis(float x) {
        return std::copysign(std::clamp((std::abs(x)-.12f)/.88f,0.f,1.f),x);
    }

public:
    static Command decode(const std::vector<float>& axes) {
        if (axes.size() < 6) return {};
        for (float value : axes) if (!std::isfinite(value)) return {};
        const float forward = axis(axes[4]);
        const float left = axis(axes[3]);
        const float triggers = std::max(0.f,-axes[2])-std::max(0.f,-axes[5]);
        const float turn = axis(std::abs(triggers) > .12f ? triggers : axes[0]);
        const float norm = std::max(1.f,std::sqrt(forward*forward+left*left+turn*turn));
        return {forward * (forward > 0 ? .6f : .4f) / norm,
                left * .4f / norm, turn * .8f / norm};
    }

    void update(Command value, bool running, Clock::time_point now = Clock::now()) {
        if (!running || now-received > std::chrono::milliseconds(250)) armed=false;
        if (running && value==Command{}) armed=true;
        command=armed ? value : Command{};
        received=now;
    }

    void advance(bool first, Clock::time_point now = Clock::now()) {
        if (first) {
            filtered={};
            mix=0;
            settle=0;
        }
        if (now-received > std::chrono::milliseconds(250)) {
            armed=false;
            command={};
        }
        for (int i=0;i<3;++i) filtered[i]+=.18f*(command[i]-filtered[i]);
        if (command!=Command{}) settle=16;
        mix+=.10f*((settle>0 ? 1.f : 0.f)-mix);
        if (settle>0) --settle;
        if (mix<.0001f) mix=0;
        if (mix>.9999f) mix=1;
    }

    float weight() const { return .5f + .5f * mix; }

    void frame(const std::vector<float>& obs, std::vector<float>& history, bool first) const {
        if (obs.size()!=631 || history.size()!=780) throw std::runtime_error("Hybrid input mismatch");
        std::move(history.begin()+78,history.end(),history.begin());
        auto dst=history.end()-78;
        std::copy_n(obs.begin()+49,3,dst);
        std::copy_n(obs.begin()+46,3,dst+3);
        std::copy(filtered.begin(),filtered.end(),dst+6);
        for (int i=0;i<23;++i) {
            const int j=order[i];
            dst[9+i]=obs[j];
            dst[32+i]=obs[23+j];
            dst[55+i]=obs[52+j]*(.4f/.25f);
        }
        if (first) for (int i=0;i<9;++i) std::copy_n(dst,78,history.begin()+78*i);
    }

    void combine(std::vector<float>& balance, const std::vector<float>& walk) const {
        if (balance.size()!=23 || walk.size()!=23) throw std::runtime_error("Hybrid output mismatch");
        for (int i=0;i<23;++i) {
            float& action=balance[order[i]];
            action+=weight()*(walk[i]*(.25f/3.2f)-action);
            if (!std::isfinite(action)) throw std::runtime_error("Non-finite hybrid action");
        }
    }
};
