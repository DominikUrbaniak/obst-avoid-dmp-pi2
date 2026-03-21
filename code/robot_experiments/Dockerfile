FROM ros:humble-ros-core
RUN apt-get update
# Install Gazebo Classic 11 and ROS integration
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        gazebo \
        libgazebo-dev \
        ros-humble-gazebo-ros-pkgs \
        ros-humble-gazebo-ros2-control && \
    rm -rf /var/lib/apt/lists/*
RUN apt-get update
RUN apt-get install -y ros-humble-gazebo-ros ros-humble-gazebo-ros2-control ros-humble-joint-state-broadcaster ros-humble-velocity-controllers
RUN apt-get install -y python3-pip ros-humble-cv-bridge
RUN pip install opencv-contrib-python==4.5.4.60 scipy pympler torch open3d scikit-learn
RUN apt-get install -y git-all
WORKDIR /workspace/src
RUN git clone https://github.com/UniversalRobots/Universal_Robots_ROS2_Description.git -b humble
RUN git clone https://gitioc.upc.edu/dominik.urbaniak/kinenik.git
RUN git clone https://github.com/davidorchansky/gazebo_ros_link_attacher -b humble-devel
RUN apt-get install -y python3-colcon-common-extensions
WORKDIR /
RUN git clone https://github.com/DominikUrbaniak/dmp_pp
WORKDIR /dmp_pp
RUN pip install -e .
WORKDIR /workspace/src
RUN apt-get install -y terminator
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ros-humble-robot-state-publisher \
    ros-humble-joint-state-publisher \
    ros-humble-joint-state-publisher-gui \
    ros-humble-xacro \
    python3-rosdep \
    ros-humble-controller-manager \
    ros-humble-ros2-control \
    ros-humble-ros2-controllers \
    ros-humble-joint-trajectory-controller \
    ros-humble-position-controllers \
    ros-humble-gripper-controllers \
    ros-humble-moveit && \
    rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/DominikUrbaniak/obst-avoid-dmp-pi2.git
WORKDIR /workspace
RUN . /opt/ros/humble/setup.sh && \
  colcon build
