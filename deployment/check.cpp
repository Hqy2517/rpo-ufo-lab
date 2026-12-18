// Offline checks only. No ROS, devices or motor I/O.
#include "joy_walk.hpp"
#include "reset_pose_check.hpp"
#include <cassert>
#include <iostream>
#include <limits>
int main(){
    using namespace std::chrono;
    JoyWalk ctrl;
    auto now = steady_clock::now();
    std::vector<float> axes{0,0,1,0,0,1,0,0};
    std::vector<float> obs(631), history(780), action(23), gait(23);
    for (int i=0; i<631; ++i) obs[i]=i*.01f;
    for (int i=0; i<23; ++i) gait[i]=float(i);
    ctrl.update({},true,now);
    ctrl.advance(true,now);
    ctrl.frame(obs,history,true);
    assert(history[0]==obs[49] && history[3]==obs[46] && history[11]==obs[12]);
    assert(history[33]==obs[29] && std::abs(history[77]-obs[74]*1.6f)<1e-5);
    assert(history[9]==history[711] && ctrl.weight()==.5f);
    axes[4]=1;
    for (int i=0; i<110; ++i) {
        now+=milliseconds(20);
        ctrl.update(ctrl.decode(axes),true,now);
        ctrl.advance(false,now);
        ctrl.frame(obs,history,false);
    }
    assert(ctrl.weight()==1 && std::abs(history[708]-.60f)<1e-5);
    ctrl.combine(action,gait);
    assert(std::abs(action[6]-.25f/3.2f)<1e-5);
    axes[4]=-1;
    assert(ctrl.decode(axes)[0]==-.4f);
    axes[4]=0;
    axes[3]=1;
    assert(ctrl.decode(axes)[1]==.4f);
    axes[3]=0;
    axes[0]=-1;
    assert(ctrl.decode(axes)[2]==-.8f);
    for(int i=0;i<150;++i) {
        now+=milliseconds(20);
        ctrl.advance(false,now);
    }
    assert(ctrl.weight()==.5f);
    ctrl.update(ctrl.decode(axes),true,now);
    ctrl.advance(false,now);
    assert(ctrl.weight()==.5f);
    std::vector<double> reference(23);
    std::vector<float> pose(23);
    assert(reset_pose_error(pose,reference).empty());
    pose[20]=-2.f;
    assert(reset_pose_error(pose,reference).find("joint 21")!=std::string::npos);
    pose[20]=std::numeric_limits<float>::quiet_NaN();
    assert(!reset_pose_error(pose,reference).empty());
    std::cout<<"Input mapping, stale command and reset checks passed\n";
}
