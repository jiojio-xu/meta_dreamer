wsl -d Ubuntu-24.04
su - clj

cd ~/smart_driving/Prj_worldmoudle
source dreamerv3/bin/activate
cd ~/smart_driving/Prj_worldmoudle/dreamerv3-main/dreamerv3-main
# python3 test_metadrive_env.py
python3 dreamerv3/main.py --configs metadrive_lane_keeping --logdir ./logs


# 替换所有文件
cp -r /mnt/d/学习/智能驾驶训练集生成/Prj_worldmoudle/* ~/smart_driving/Prj_worldmoudle/
# 替换单个文件
cp /mnt/d/学习/智能驾驶训练集生成/Prj_worldmoudle/dreamerv3-main/dreamerv3-main/eval_render.py /home/clj/smart_driving/Prj_worldmoudle/dreamerv3-main/dreamerv3-main/ 