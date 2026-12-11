"""Scene constants, G1 + Dex1 + brush URDF builder, and MuJoCo MJCF painting scene builder.

The generated URDF (`models/g1_dex1_paint.urdf`) and MJCF (`models/scene_g1_paint.xml`)
share the exact same joint tree, inertias, and brush-tip frame so Pinocchio RNEA gravity
feedforward and FK/IK match MuJoCo dynamics to sub-millimeter precision.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
MODELS_DIR = SIM_DIR / "models"
MESHES_DIR = MODELS_DIR / "meshes"

REPO_ROOT = SIM_DIR.parents[2]
G1_URDF_SRC = REPO_ROOT / "skills/g1d_gomoku/models/g1/assets/g1_body29_hand14.urdf"
G1_MJCF_SRC = REPO_ROOT / "skills/g1d_chess/assets/models/g1/g1_body29.xml"
G1_MESHES_SRC = REPO_ROOT / "skills/g1d_gomoku/models/g1/assets/meshes"
G1_DEX3_MJCF_SRC = REPO_ROOT / "skills/g1d_chess/assets/models/g1/g1_body29_hand14.xml"
DEX1_MESHES_SRC = REPO_ROOT / "skills/r17a_bathroom_tidy/assets/r1_7a_dex1/meshes"

PELVIS_WORLD_Z = 0.793

# Tool transforms in <side>_wrist_yaw_link frame:
# Dex1 base sits at (0.0485, +/-0.003, 0.02); finger pads close around x=0.1485.
# Right hand holds a vertical paintbrush whose bristle tip is at (0.1485, 0.0, -0.095).
RIGHT_TOOL_TIP = (0.1485, 0.0, -0.095)
LEFT_TOOL_TIP = (0.1485, 0.0, 0.020)

RIGHT_TOOL_TRANSFORM = [
    [1.0, 0.0, 0.0, RIGHT_TOOL_TIP[0]],
    [0.0, 1.0, 0.0, RIGHT_TOOL_TIP[1]],
    [0.0, 0.0, 1.0, RIGHT_TOOL_TIP[2]],
    [0.0, 0.0, 0.0, 1.0],
]
LEFT_TOOL_TRANSFORM = [
    [1.0, 0.0, 0.0, LEFT_TOOL_TIP[0]],
    [0.0, 1.0, 0.0, LEFT_TOOL_TIP[1]],
    [0.0, 0.0, 1.0, LEFT_TOOL_TIP[2]],
    [0.0, 0.0, 0.0, 1.0],
]

# Dex3 variant: a ballpoint pen welded in the right Dex3 fist. The pen axis is the wrist z axis.
# PEN_TOOL_TIP is the tool centre point (TCP) at mid spring travel. Calibration knob: on the real
# robot this comes from measuring the grasped pen, not from this guess.
PEN_TOOL_TIP = (0.13, 0.0, -0.095)  # y=0.03 (palm side) leaves one Golden Gate point out of reach
PEN_TOOL_TRANSFORM = [
    [1.0, 0.0, 0.0, PEN_TOOL_TIP[0]],
    [0.0, 1.0, 0.0, PEN_TOOL_TIP[1]],
    [0.0, 0.0, 1.0, PEN_TOOL_TIP[2]],
    [0.0, 0.0, 0.0, 1.0],
]
PEN_SPRING_TRAVEL_M = 0.006  # total travel of the spring-loaded pen holder
PEN_SPRING_PRELOAD_M = 0.003  # free tip sits this far below the TCP
PEN_SPRING_STIFFNESS = 150.0  # N/m -> 0.45 N at mid travel
PEN_INK_HEX = "#1a237e"
# Standing robot: the tool height is off by several mm and changes over the paper, so 6 mm of
# travel loses contact (measured: contact 20% of the time). Longer, softer spring, same 0.45 N.
WBC_PEN_SPRING = {"travel": 0.015, "preload": 0.0075, "stiffness": 60.0}

# Dex3-1 DDS motor order (HandCmd_/HandState_ index 0..6) per side.
DEX3_JOINT_NAMES = {
    "left": tuple(f"left_hand_{n}_joint" for n in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")),
    "right": tuple(f"right_hand_{n}_joint" for n in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")),
}
DEX3_OPEN_Q7 = {"left": [0.0] * 7, "right": [0.0] * 7}
DEX3_CLOSE_Q7 = {
    "left": [0.0, 0.35, 0.65, -0.75, -0.65, -0.75, -0.65],
    "right": [0.0, -0.35, -0.65, 0.75, 0.65, 0.75, 0.65],
}

# Painting workspace in URDF pelvis frame (world_z = pelvis_z + PELVIS_WORLD_Z):
# Centered comfortably in front of the right arm (y in [-0.260, -0.080]) so shoulder_roll stays < 0 (zero torso collision).
TABLE_TOP_PELVIS_Z = -0.024
PAPER_SURFACE_PELVIS_Z = -0.020
# Paper UV convention (matches render_preview SVG and robot front view):
#   u in [0, 0.180] m runs left-to-right across the paper -> pelvis -Y: y = -0.080 - u  ([-0.080 .. -0.260])
#   v in [0, 0.120] m runs top-to-bottom down the paper   -> pelvis -X: x =  0.370 - v  ([ 0.370 ..  0.250])
PAPER_SIZE_UV_M = (0.180, 0.120)  # 18 cm x 12 cm (3:2 aspect matching Golden Gate Bridge 1688x1126)
PAPER_TOP_LEFT_PELVIS = (0.380, -0.095, PAPER_SURFACE_PELVIS_Z)  # (u=0, v=0) -> x in [0.26,0.38], y in [-0.275,-0.095]
PAPER_CENTER_PELVIS = (0.320, -0.185, PAPER_SURFACE_PELVIS_Z)

# Palette & water cups on the outer right side of the paper (pelvis y = -0.310 .. -0.352):
PALETTE_HEX = {
    "sky_blue": "#7fb5e6",
    "sea_blue": "#1f4e8c",
    "hill_ochre": "#8b6b43",
    "bridge_red": "#c83e2b",
    "cloud_gold": "#e8c89b",
}

STATIONS_PELVIS = {
    "sky_blue": (0.265, -0.302, -0.012),
    "sea_blue": (0.300, -0.302, -0.012),
    "hill_ochre": (0.335, -0.302, -0.012),
    "bridge_red": (0.265, -0.338, -0.012),
    "cloud_gold": (0.300, -0.338, -0.012),
    "water": (0.335, -0.338, -0.008),
}

CANVAS_TEX_W = 900  # 5 px per mm along u (180 mm)
CANVAS_TEX_H = 600  # 5 px per mm along v (120 mm)


def hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def hex_to_bgr255(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def uv_to_pelvis_xyz(u: float, v: float) -> tuple[float, float, float]:
    return (
        PAPER_TOP_LEFT_PELVIS[0] - float(v),
        PAPER_TOP_LEFT_PELVIS[1] - float(u),
        PAPER_SURFACE_PELVIS_Z,
    )


def pelvis_xy_to_uv(x: float, y: float) -> tuple[float, float]:
    u = PAPER_TOP_LEFT_PELVIS[1] - float(y)
    v = PAPER_TOP_LEFT_PELVIS[0] - float(x)
    return (u, v)


def ensure_meshes() -> None:
    MESHES_DIR.mkdir(parents=True, exist_ok=True)
    sources = list(G1_MESHES_SRC.glob("*.STL")) + [
        DEX1_MESHES_SRC / "Dex1_base_link.STL",
        DEX1_MESHES_SRC / "Dex1_finger_link_1.STL",
        DEX1_MESHES_SRC / "Dex1_finger_link_2.STL",
        DEX1_MESHES_SRC / "Camera.STL",
    ]
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Required mesh missing: {src}")
        dst = MESHES_DIR / src.name
        rel = os.path.relpath(src, MESHES_DIR)
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink() and os.readlink(dst) == rel:
                continue
            dst.unlink()
        dst.symlink_to(rel)


def _dex1_urdf_elements(side: str, with_brush: bool) -> list[ET.Element]:
    y_mount = -0.003 if side == "left" else 0.003
    elems: list[ET.Element] = []

    def xml(s: str) -> ET.Element:
        return ET.fromstring(s.strip())

    elems.append(
        xml(f"""
        <joint name="{side}_dex1_base_joint" type="fixed">
          <origin xyz="0.0485 {y_mount} 0.02" rpy="0 0 0"/>
          <parent link="{side}_wrist_yaw_link"/>
          <child link="{side}_dex1_base_link"/>
        </joint>
        """)
    )
    elems.append(
        xml(f"""
        <link name="{side}_dex1_base_link">
          <inertial>
            <origin xyz="0.038124 -5.1021E-05 7.257E-05" rpy="0 0 0"/>
            <mass value="0.3649"/>
            <inertia ixx="0.00013059" ixy="6.8208E-08" ixz="-8.5905E-08" iyy="9.1848E-05" iyz="-5.2808E-07" izz="7.1401E-05"/>
          </inertial>
          <visual>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <geometry><mesh filename="meshes/Dex1_base_link.STL"/></geometry>
          </visual>
        </link>
        """)
    )
    elems.append(
        xml(f"""
        <joint name="{side}_dex1_finger_joint_1" type="prismatic">
          <origin xyz="0.0633 0.024916 0.010658" rpy="0 0 0"/>
          <parent link="{side}_dex1_base_link"/>
          <child link="{side}_dex1_finger_link_1"/>
          <axis xyz="0 -1 0"/>
          <limit lower="0" upper="0.041" effort="20" velocity="0.2"/>
        </joint>
        """)
    )
    elems.append(
        xml(f"""
        <link name="{side}_dex1_finger_link_1">
          <inertial>
            <origin xyz="0.010081 -0.013559 -0.00195" rpy="0 0 0"/>
            <mass value="0.092189"/>
            <inertia ixx="2.5828E-05" ixy="-5.9643E-07" ixz="7.4348E-07" iyy="1.5329E-05" iyz="-7.9102E-08" izz="3.671E-05"/>
          </inertial>
          <visual>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <geometry><mesh filename="meshes/Dex1_finger_link_1.STL"/></geometry>
          </visual>
        </link>
        """)
    )
    elems.append(
        xml(f"""
        <joint name="{side}_dex1_finger_joint_2" type="prismatic">
          <origin xyz="0.0633 -0.024916 -0.010658" rpy="0 0 0"/>
          <parent link="{side}_dex1_base_link"/>
          <child link="{side}_dex1_finger_link_2"/>
          <axis xyz="0 1 0"/>
          <limit lower="0" upper="0.041" effort="20" velocity="0.2"/>
        </joint>
        """)
    )
    elems.append(
        xml(f"""
        <link name="{side}_dex1_finger_link_2">
          <inertial>
            <origin xyz="0.010081 0.013559 0.00195" rpy="0 0 0"/>
            <mass value="0.092189"/>
            <inertia ixx="2.5828E-05" ixy="5.9643E-07" ixz="-7.4348E-07" iyy="1.5329E-05" iyz="-7.9102E-08" izz="3.671E-05"/>
          </inertial>
          <visual>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <geometry><mesh filename="meshes/Dex1_finger_link_2.STL"/></geometry>
          </visual>
        </link>
        """)
    )
    elems.append(
        xml(f"""
        <joint name="{side}_dex1_camera_joint" type="fixed">
          <origin xyz="0.068743 0 0.047476" rpy="1.5708 0.5236 0"/>
          <parent link="{side}_dex1_base_link"/>
          <child link="{side}_dex1_camera_link"/>
        </joint>
        """)
    )
    elems.append(
        xml(f"""
        <link name="{side}_dex1_camera_link">
          <inertial>
            <origin xyz="-0.015578 -0.0064842 -5.8235E-05" rpy="0 0 0"/>
            <mass value="0.021494"/>
            <inertia ixx="6.1432E-06" ixy="1.4654E-07" ixz="-2.1999E-08" iyy="3.395E-06" iyz="-2.18E-08" izz="4.1823E-06"/>
          </inertial>
          <visual>
            <origin xyz="0 0 0" rpy="0 0 0"/>
            <geometry><mesh filename="meshes/Camera.STL"/></geometry>
          </visual>
        </link>
        """)
    )
    if with_brush:
        elems.append(
            xml(f"""
            <joint name="{side}_brush_joint" type="fixed">
              <origin xyz="{RIGHT_TOOL_TIP[0]} {RIGHT_TOOL_TIP[1]} {RIGHT_TOOL_TIP[2]}" rpy="0 0 0"/>
              <parent link="{side}_wrist_yaw_link"/>
              <child link="{side}_brush_tip_link"/>
            </joint>
            """)
        )
        elems.append(
            xml(f"""
            <link name="{side}_brush_tip_link">
              <inertial>
                <origin xyz="0 0 0.075" rpy="0 0 0"/>
                <mass value="0.035"/>
                <inertia ixx="5e-5" ixy="0" ixz="0" iyy="5e-5" iyz="0" izz="2e-6"/>
              </inertial>
            </link>
            """)
        )
    return elems


def build_urdf(hand: str = "dex1") -> Path:
    ensure_meshes()
    tree = ET.parse(G1_URDF_SRC)
    root = tree.getroot()
    root.attrib["name"] = "g1_dex3_pen" if hand == "dex3" else "g1_dex1_paint"

    if hand == "dex3":
        # Keep the Dex3 hands of g1_body29_hand14.urdf; weld the pen TCP to the right wrist.
        tx, ty, tz = PEN_TOOL_TIP
        root.append(
            ET.fromstring(
                f"""<joint name="right_pen_joint" type="fixed">
                  <origin xyz="{tx} {ty} {tz}" rpy="0 0 0"/>
                  <parent link="right_wrist_yaw_link"/>
                  <child link="right_pen_tip_link"/>
                </joint>"""
            )
        )
        root.append(
            ET.fromstring(
                """<link name="right_pen_tip_link">
                  <inertial>
                    <origin xyz="0 0 0.052" rpy="0 0 0"/>
                    <mass value="0.025"/>
                    <inertia ixx="2e-5" ixy="0" ixz="0" iyy="2e-5" iyz="0" izz="1e-6"/>
                  </inertial>
                </link>"""
            )
        )
    else:
        # Strip three-finger hand links and joints from g1_body29_hand14.urdf
        for child in [c for c in root if "_hand_" in c.attrib.get("name", "")]:
            root.remove(child)
        for elem in _dex1_urdf_elements("left", with_brush=False):
            root.append(elem)
        for elem in _dex1_urdf_elements("right", with_brush=True):
            root.append(elem)

    # Tighten shoulder_roll joint bounds in the painting URDF so redundant 7-DoF IK never flips
    # elbow-inward into the torso (matching g1d_chess motion_harness tabletop posture bounds)!
    for jnt in root.findall("joint"):
        jname = jnt.attrib.get("name", "")
        lim = jnt.find("limit")
        if lim is None:
            continue
        if jname == "right_shoulder_roll_joint":
            lim.attrib["upper"] = "-0.05"
        elif jname == "left_shoulder_roll_joint":
            lim.attrib["lower"] = "0.0"

    ET.indent(tree, space="  ")
    urdf_path = MODELS_DIR / ("g1_dex3_pen.urdf" if hand == "dex3" else "g1_dex1_paint.urdf")
    tree.write(urdf_path, encoding="utf-8", xml_declaration=True)
    return urdf_path


def _dex1_mjcf_children(side: str, with_brush: bool) -> list[ET.Element]:
    y_mount = -0.003 if side == "left" else 0.003
    wrist_cam_name = f"{side}_wrist_camera"
    # Wrist camera looks forward/down toward the gripper jaws & brush tip:
    # In MuJoCo camera frame, camera looks along -Z, +X right, +Y up.
    # Placed above the Dex1 base looking toward (0.15, 0, -0.08) in wrist_yaw_link.
    cam_pos = "0.055 0 0.085"
    # xyaxes: +X_cam = (0, -1, 0), +Y_cam = (0.766, 0, 0.643) -> -Z_cam = (0.643, 0, -0.766) (forward & down ~50 deg)
    cam_xyaxes = "0 -1 0 0.766 0 0.643"

    brush_xml = ""
    if with_brush:
        tx, ty, tz = RIGHT_TOOL_TIP
        brush_xml = f"""
        <body name="{side}_brush_holder" pos="{tx} {ty} {tz}">
          <inertial pos="0 0 0.075" mass="0.035" diaginertia="5e-5 5e-5 2e-6"/>
          <!-- Wooden brush handle gripped between Dex1 fingers -->
          <geom name="brush_handle" type="cylinder" fromto="0 0 0.028 0 0 0.175" size="0.0045"
                rgba="0.58 0.36 0.16 1" contype="0" conaffinity="0"/>
          <!-- Silver metal ferrule -->
          <geom name="brush_ferrule" type="cylinder" fromto="0 0 0.012 0 0 0.028" size="0.005"
                rgba="0.78 0.80 0.84 1" contype="0" conaffinity="0"/>
          <!-- Bristle tuft (color updates dynamically in simulator when dipped in paint/water!) -->
          <geom name="brush_bristles" type="capsule" fromto="0 0 0.002 0 0 0.012" size="0.0032"
                rgba="0.92 0.88 0.78 1" contype="0" conaffinity="0"/>
          <site name="brush_tip" pos="0 0 0" size="0.0025" rgba="0.95 0.25 0.2 0.9"/>
        </body>
        """

    dex_body = ET.fromstring(
        f"""
        <body name="{side}_dex1_base_link" pos="0.0485 {y_mount} 0.02">
          <inertial pos="0.038124 -5.1021e-05 7.257e-05" mass="0.3649"
                    diaginertia="0.00013059 9.1848e-05 7.1401e-05"/>
          <geom class="visual" material="dex_dark" mesh="Dex1_base_link"/>
          <geom pos="0.068743 0 0.047476" euler="1.5708 0.5236 0" class="visual" material="dex_dark" mesh="Camera"/>
          <camera name="{wrist_cam_name}" pos="{cam_pos}" xyaxes="{cam_xyaxes}" fovy="68"/>
          <body name="{side}_dex1_finger_link_1" pos="0.0633 0.024916 0.010658">
            <inertial pos="0.010081 -0.013559 -0.00195" mass="0.092189"
                      diaginertia="2.5828e-05 1.5329e-05 3.671e-05"/>
            <joint name="{side}_dex1_finger_joint_1" type="slide" axis="0 -1 0" range="0 0.041" damping="2.0" armature="0.005"/>
            <geom class="visual" material="dex_finger" mesh="Dex1_finger_link_1"/>
          </body>
          <body name="{side}_dex1_finger_link_2" pos="0.0633 -0.024916 -0.010658">
            <inertial pos="0.010081 0.013559 0.00195" mass="0.092189"
                      diaginertia="2.5828e-05 1.5329e-05 3.671e-05"/>
            <joint name="{side}_dex1_finger_joint_2" type="slide" axis="0 1 0" range="0 0.041" damping="2.0" armature="0.005"/>
            <geom class="visual" material="dex_finger" mesh="Dex1_finger_link_2"/>
          </body>
        </body>
        """.strip()
    )
    children = [dex_body]
    if brush_xml:
        children.append(ET.fromstring(brush_xml.strip()))
    return children


def _dex3_mjcf_graft(wrist: ET.Element, side: str, src_root: ET.Element) -> None:
    """Replace the rubber hand on `wrist` with the Dex3 hand of g1_body29_hand14.xml (visual only)."""
    src = src_root.find(f".//body[@name='{side}_wrist_yaw_link']")
    assert src is not None
    wrist.find("inertial").attrib = dict(src.find("inertial").attrib)  # wrist + palm lumped
    for geom in list(wrist.findall("geom")):
        if "rubber_hand" in geom.attrib.get("mesh", ""):
            wrist.remove(geom)
    for geom in src.findall("geom"):
        if geom.attrib.get("contype") == "0" and "hand_palm" in geom.attrib.get("mesh", ""):
            wrist.append(geom)
    for body in src.findall("body"):
        # Fingers do not collide: the pen is welded, so finger contact would only add noise.
        for parent in body.iter("body"):
            for geom in list(parent.findall("geom")):
                if geom.attrib.get("contype") != "0":
                    parent.remove(geom)
        wrist.append(body)
    y_mount = -0.003 if side == "left" else 0.003
    ET.SubElement(
        wrist,
        "camera",
        {"name": f"{side}_wrist_camera", "pos": f"0.1035 {y_mount} 0.105", "xyaxes": "0 -1 0 0.766 0 0.643", "fovy": "68"},
    )


def _pen_mjcf_body(
    travel: float = PEN_SPRING_TRAVEL_M, preload: float = PEN_SPRING_PRELOAD_M, stiffness: float = PEN_SPRING_STIFFNESS
) -> ET.Element:
    """Spring-loaded pen: holder welded to the wrist, cartridge on a slide joint.

    `brush_tip` is the TCP (same frame as the URDF pen link). `pen_tip` is the real ball tip.
    Only the ball collides, and only with `paper_collision`.
    """
    tx, ty, tz = PEN_TOOL_TIP
    return ET.fromstring(
        f"""
        <body name="right_pen_holder" pos="{tx} {ty} {tz}">
          <inertial pos="0 0 0.06" mass="0.02" diaginertia="2e-5 2e-5 1e-6"/>
          <geom name="pen_barrel" type="cylinder" fromto="0 0 0.014 0 0 0.14" size="0.005"
                rgba="0.10 0.14 0.50 1" contype="0" conaffinity="0"/>
          <site name="brush_tip" pos="0 0 0" size="0.0015" rgba="0.95 0.25 0.2 0.6"/>
          <body name="right_pen_cartridge" pos="0 0 {-preload}">
            <inertial pos="0 0 0.02" mass="0.005" diaginertia="1e-6 1e-6 1e-7"/>
            <joint name="pen_spring" type="slide" axis="0 0 1" range="0 {travel}"
                   stiffness="{stiffness}" damping="1.0" frictionloss="0"/>
            <geom name="pen_refill" type="cylinder" fromto="0 0 0.002 0 0 0.03" size="0.0012"
                  rgba="0.8 0.8 0.82 1" contype="0" conaffinity="0"/>
            <geom name="pen_tip_ball" type="sphere" pos="0 0 0.001" size="0.001" rgba="0.1 0.1 0.1 1"
                  contype="2" conaffinity="0" friction="0.3 0.005 0.0001" solref="0.004 1"/>
            <site name="pen_tip" pos="0 0 0" size="0.001"/>
          </body>
        </body>
        """.strip()
    )


# Tag sheets for the standing robot: A4 pages full of AprilTags (36h11), put by hand next to
# the paper. The head camera sees them and gives the torso pose in the station frame
# (src/tag_pose.py). A4 is the largest size that can be printed, so there are several sheets.
# Nobody places a sheet to the millimetre: the tracker measures where the sheets really are
# before it sends a pose (tag_pose.survey), and the "far" sheet defines the station frame.
A4_PX = (2480, 3508)  # short side, long side at TAG_PRINT_DPI
TAG_PRINT_DPI = 300
TAG_SIDE_PX, TAG_PITCH_PX = 480, 660  # whole pixels at 300 dpi: 40.64 mm tags, 55.88 mm apart
TAG_PRINT_MARGIN_PX = 120  # 10 mm: no tag closer to the sheet edge (printers leave a border)
TAG_SIZE_M = TAG_SIDE_PX / TAG_PRINT_DPI * 0.0254
# origin_uv: paper coordinates (u to the robot's right, v toward the robot) of the sheet corner
# that is far-left for the robot. Tag ids of a sheet start at first_id, row by row.
TAG_SHEETS = {
    "far": {"origin_uv": (-0.010, -0.225), "landscape": True, "first_id": 0},  # beyond the far paper edge
    "left": {"origin_uv": (-0.225, -0.225), "landscape": False, "first_id": 20},  # left of the far sheet and the paper
}
TAG_REFERENCE_SHEET = "far"
TAG_SHEET_PELVIS_Z = TABLE_TOP_PELVIS_Z + 0.0002
# Simulation only: how far each sheet really lies from its nominal place (dx m, dy m, turn rad
# about its centre). The tracker does not know these numbers; its survey must find them.
WBC_SHEET_PLACEMENT_ERROR = {"far": (0.002, -0.0015, -0.009), "left": (-0.0025, 0.003, 0.017)}
# Head camera of the G1 (d435_link in the URDF). Width, height, vertical field of view.
HEAD_CAMERA = {"width": 1280, "height": 720, "fovy_deg": 42.0}
# Camera axes in d435_link (x forward, y left, z up): OpenCV optical frame and MuJoCo camera frame.
D435_OPTICAL_IN_LINK = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
D435_MUJOCO_IN_LINK = [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def _sheet_grid(name: str):
    """(width px, height px, [(tag id, left px, top px)]) of one sheet, as the robot sees it."""
    spec = TAG_SHEETS[name]
    width, height = (A4_PX[1], A4_PX[0]) if spec["landscape"] else A4_PX
    room = 2 * TAG_PRINT_MARGIN_PX + TAG_SIDE_PX
    columns, rows = (width - room) // TAG_PITCH_PX + 1, (height - room) // TAG_PITCH_PX + 1
    left = (width - (columns - 1) * TAG_PITCH_PX - TAG_SIDE_PX) // 2
    top = (height - (rows - 1) * TAG_PITCH_PX - TAG_SIDE_PX) // 2
    tags = [(spec["first_id"] + row * columns + column, left + column * TAG_PITCH_PX, top + row * TAG_PITCH_PX)
            for row in range(rows) for column in range(columns)]
    return width, height, tags


def tag_sheets_layout() -> dict:
    """{sheet: {tag id: 4x3 corners in the layout frame}} at the nominal sheet places.

    Corner order: top-left, top-right, bottom-right, bottom-left of the tag image.
    """
    metre = 0.0254 / TAG_PRINT_DPI
    result = {}
    for name, spec in TAG_SHEETS.items():
        u0, v0 = spec["origin_uv"]
        result[name] = {
            tag_id: np.array([[*uv_to_pelvis_xyz(u0 + x * metre, v0 + y * metre)[:2], TAG_SHEET_PELVIS_Z]
                              for x, y in ((left, top), (left + TAG_SIDE_PX, top),
                                           (left + TAG_SIDE_PX, top + TAG_SIDE_PX), (left, top + TAG_SIDE_PX))])
            for tag_id, left, top in _sheet_grid(name)[2]
        }
    return result


def tag_sheet_image(name: str) -> np.ndarray:
    """One A4 sheet at TAG_PRINT_DPI, as the robot sees it on the table."""
    width, height, tags = _sheet_grid(name)
    sheet = np.full((height, width), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for tag_id, left, top in tags:
        sheet[top : top + TAG_SIDE_PX, left : left + TAG_SIDE_PX] = cv2.aruco.generateImageMarker(dictionary, tag_id, TAG_SIDE_PX)
    text = f"g1d_draw tag sheet '{name}' - A4 at 100% - black square = {TAG_SIZE_M * 1000:.1f} mm - this edge toward the robot"
    cv2.putText(sheet, text, (150, height - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3)
    return sheet


def write_tag_sheets(directory: Path) -> list[Path]:
    """PNG of every sheet (simulation texture), and a PDF to print on A4 at 100% when Pillow is there."""
    paths = []
    for name in TAG_SHEETS:
        image = tag_sheet_image(name)
        cv2.imwrite(str(directory / f"tag_sheet_{name}.png"), image)
        try:
            from PIL import Image
        except ImportError:  # the WBC environment has no Pillow; it only needs the PNG
            continue
        Image.init()
        Image.fromarray(image).convert("1").save(directory / f"tag_sheet_{name}.pdf", resolution=TAG_PRINT_DPI)
        paths.append(directory / f"tag_sheet_{name}.pdf")
    return paths


def head_camera_matrix() -> np.ndarray:
    """Pinhole matrix of the simulated head camera, for pixel-centre coordinates."""
    width, height = HEAD_CAMERA["width"], HEAD_CAMERA["height"]
    focal = (height / 2.0) / np.tan(np.radians(HEAD_CAMERA["fovy_deg"]) / 2.0)
    return np.array([[focal, 0.0, (width - 1) / 2.0], [0.0, focal, (height - 1) / 2.0], [0.0, 0.0, 1.0]])


def sheet_true_transform(name: str) -> np.ndarray:
    """Simulation truth: 4x4 map from the nominal to the real points of a sheet (layout frame)."""
    real_centre, turn, _ = sheet_placement(name)
    nominal_centre = real_centre - WBC_SHEET_PLACEMENT_ERROR[name][:2]
    transform = np.eye(4)
    transform[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    transform[:2, 3] = real_centre - transform[:2, :2] @ nominal_centre
    return transform


def sheet_placement(name: str):
    """Simulation truth: (centre xy in the layout frame, turn) of a sheet as it really lies."""
    width, height, _ = _sheet_grid(name)
    metre = 0.0254 / TAG_PRINT_DPI
    u0, v0 = TAG_SHEETS[name]["origin_uv"]
    centre = np.array(uv_to_pelvis_xyz(u0 + width * metre / 2, v0 + height * metre / 2)[:2])
    dx, dy, turn = WBC_SHEET_PLACEMENT_ERROR[name]
    return centre + [dx, dy], turn, (width * metre / 2, height * metre / 2)


def _station_body(base_z: float, pen_only: bool = False) -> ET.Element:
    """Table, paper and palette. `base_z` is the world height of the pelvis-frame origin of the layout.

    `pen_only` (standing robot): no palette, and nothing collides except the pen ball on the paper.
    ponytail: the table does not stop the arm or the legs there; add table collision once the
    robot footprint and table shape of the real cell are known.
    """
    # Add studio lighting, painting table, paper canvas, pigment dishes, water cup, and overview cameras
    table_z_world = base_z + TABLE_TOP_PELVIS_Z
    paper_z_world = base_z + PAPER_SURFACE_PELVIS_Z
    px, py, _ = PAPER_CENTER_PELVIS
    half_u, half_v = PAPER_SIZE_UV_M[0] / 2.0, PAPER_SIZE_UV_M[1] / 2.0

    scene_xml = f"""
    <body name="painting_station" pos="0 0 0">
      <camera name="overview_camera" pos="0.80 -0.68 1.36" xyaxes="0.62 0.78 0 -0.35 0.28 0.89" fovy="46"/>
      <camera name="canvas_top_camera" pos="{px} {py} {paper_z_world + 0.34}" xyaxes="0 -1 0 1 0 0" fovy="38"/>

      <!-- Wooden Tabletop & Legs -->
      <geom name="table_top" type="box" pos="0.33 -0.18 {table_z_world - 0.018}" size="0.22 0.28 0.018"
            material="wood_table"/>
      <geom name="table_leg_fl" type="cylinder" fromto="0.14 0.06 0 0.14 0.06 {table_z_world - 0.036}" size="0.018"
            rgba="0.22 0.22 0.24 1"/>
      <geom name="table_leg_fr" type="cylinder" fromto="0.14 -0.42 0 0.14 -0.42 {table_z_world - 0.036}" size="0.018"
            rgba="0.22 0.22 0.24 1"/>
      <geom name="table_leg_bl" type="cylinder" fromto="0.52 0.06 0 0.52 0.06 {table_z_world - 0.036}" size="0.018"
            rgba="0.22 0.22 0.24 1"/>
      <geom name="table_leg_br" type="cylinder" fromto="0.52 -0.42 0 0.52 -0.42 {table_z_world - 0.036}" size="0.018"
            rgba="0.22 0.22 0.24 1"/>

      <!-- Backing board & Textured Watercolor Paper Canvas -->
      <!-- Local box +X = (0,-1,0) [u: left->right], local +Y = (1,0,0) [-v: bottom->top] so OpenGL/MuJoCo
           top face maps texture row 0 (v=0) to +X (top of canvas) and col 0 (u=0) to +Y (left of canvas)! -->
      <geom name="canvas_backing" type="box" pos="{px} {py} {paper_z_world - 0.0025}"
            size="{half_u + 0.008} {half_v + 0.008} 0.0015" xyaxes="0 -1 0 1 0 0"
            rgba="0.86 0.84 0.80 1" contype="0" conaffinity="0"/>
      <geom name="paper_canvas" type="box" pos="{px} {py} {paper_z_world - 0.0005}"
            size="{half_u} {half_v} 0.0005" xyaxes="0 -1 0 1 0 0"
            material="canvas_mat" contype="0" conaffinity="0"/>
      <!-- Invisible paper slab. Only the pen ball (contype 2) collides with it. -->
      <geom name="paper_collision" type="box" pos="{px} {py} {paper_z_world - 0.01}"
            size="{half_u} {half_v} 0.01" xyaxes="0 -1 0 1 0 0"
            rgba="0 0 0 0" group="3" contype="0" conaffinity="2"/>

      <!-- Palette tray -->
      <geom name="palette_tray" type="box" pos="0.300 -0.320 {table_z_world + 0.003}"
            size="0.065 0.048 0.003" rgba="0.93 0.93 0.95 1" contype="0" conaffinity="0"/>
    </body>
    """
    station_body = ET.fromstring(scene_xml.strip())

    # Add paint wells and water cup
    for name, (sx, sy, sz) in STATIONS_PELVIS.items():
        wz = base_z + sz
        if name == "water":
            ET.SubElement(
                station_body,
                "geom",
                {
                    "name": "water_cup_wall",
                    "type": "cylinder",
                    "pos": f"{sx} {sy} {table_z_world + 0.014}",
                    "size": "0.024 0.014",
                    "rgba": "0.82 0.88 0.94 0.55",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
            ET.SubElement(
                station_body,
                "geom",
                {
                    "name": "water_liquid",
                    "type": "cylinder",
                    "pos": f"{sx} {sy} {wz}",
                    "size": "0.021 0.006",
                    "rgba": "0.35 0.68 0.92 0.75",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
        else:
            r, g, b = hex_to_rgb01(PALETTE_HEX[name])
            ET.SubElement(
                station_body,
                "geom",
                {
                    "name": f"well_rim_{name}",
                    "type": "cylinder",
                    "pos": f"{sx} {sy} {table_z_world + 0.008}",
                    "size": "0.019 0.005",
                    "rgba": "0.85 0.85 0.88 1",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
            ET.SubElement(
                station_body,
                "geom",
                {
                    "name": f"pigment_{name}",
                    "type": "cylinder",
                    "pos": f"{sx} {sy} {wz}",
                    "size": "0.016 0.004",
                    "rgba": f"{r:.3f} {g:.3f} {b:.3f} 1",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )

    if pen_only:
        for name in TAG_SHEETS:  # same texture mapping as paper_canvas
            (cx, cy), turn, (half_u, half_v) = sheet_placement(name)
            c, sn = np.cos(turn), np.sin(turn)
            ET.SubElement(station_body, "geom", {
                "name": f"tag_sheet_{name}", "type": "box", "pos": f"{cx} {cy} {base_z + TAG_SHEET_PELVIS_Z - 0.0001}",
                "size": f"{half_u} {half_v} 0.0001", "xyaxes": f"{sn} {-c} 0 {c} {sn} 0", "material": f"tag_sheet_{name}_mat",
            })
        # A table that holds the paper and the sheets.
        station_body.find("geom[@name='table_top']").attrib.update(
            pos=f"0.39 -0.14 {table_z_world - 0.018}", size="0.28 0.32 0.018")
        for leg, (lx, ly) in {"fl": (0.14, 0.14), "fr": (0.14, -0.42), "bl": (0.64, 0.14), "br": (0.64, -0.42)}.items():
            station_body.find(f"geom[@name='table_leg_{leg}']").attrib["fromto"] = f"{lx} {ly} 0 {lx} {ly} {table_z_world - 0.036}"
        for geom in list(station_body.findall("geom")):
            name = geom.attrib.get("name", "")
            if name.startswith(("palette", "well_", "pigment_", "water_")):
                station_body.remove(geom)
            elif name != "paper_collision":
                geom.attrib.update(contype="0", conaffinity="0")
    return station_body


def build_mjcf(hand: str = "dex1") -> Path:
    ensure_meshes()
    blank_canvas = MODELS_DIR / "canvas_blank.png"
    img = np.full((CANVAS_TEX_H, CANVAS_TEX_W, 3), 250, dtype=np.uint8)
    # Subtle warm paper border
    cv2.rectangle(img, (0, 0), (CANVAS_TEX_W - 1, CANVAS_TEX_H - 1), (215, 220, 225), 2)
    cv2.imwrite(str(blank_canvas), img)

    tree = ET.parse(G1_MJCF_SRC)
    root = tree.getroot()
    root.attrib["model"] = "g1_dex1_paint_scene"

    # Set 2 ms physics step (500 Hz) and smooth joint frictionloss so wrist PD gains (kp=40) track sub-mm!
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib["timestep"] = "0.002"
    option.attrib["integrator"] = "implicitfast"

    for jnt_default in root.findall(".//default[@class='g1']/joint"):
        jnt_default.attrib["frictionloss"] = "0.02"
        jnt_default.attrib["damping"] = "0.1"

    # Ensure offscreen framebuffer is large enough for HD video & cameras
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_el = visual.find("global")
    if global_el is None:
        global_el = ET.SubElement(visual, "global")
    global_el.attrib["offwidth"] = "1920"
    global_el.attrib["offheight"] = "1080"

    # Update assets: remove missing rubber_hand meshes, add Dex1 meshes & canvas texture
    asset = root.findall("asset")[0]
    for m in list(asset.findall("mesh")):
        if "rubber_hand" in m.attrib.get("file", ""):
            asset.remove(m)
    if hand == "dex3":
        hand_meshes = [
            f"{side}_hand_{part}_link.STL"
            for side in ("left", "right")
            for part in ("palm", "thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
        ]
    else:
        hand_meshes = ["Dex1_base_link.STL", "Dex1_finger_link_1.STL", "Dex1_finger_link_2.STL", "Camera.STL"]
    for hand_mesh in hand_meshes:
        ET.SubElement(asset, "mesh", {"file": hand_mesh})
    ET.SubElement(asset, "material", {"name": "dex_dark", "rgba": "0.16 0.17 0.19 1", "specular": "0.4"})
    ET.SubElement(asset, "material", {"name": "dex_finger", "rgba": "0.32 0.34 0.38 1", "specular": "0.5"})
    ET.SubElement(
        asset,
        "texture",
        {"name": "canvas_tex", "type": "2d", "file": "canvas_blank.png"},
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "canvas_mat",
            "texture": "canvas_tex",
            "texuniform": "false",
            "specular": "0.08",
            "shininess": "0.1",
            "reflectance": "0.0",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "wood_table", "rgba": "0.46 0.34 0.23 1", "specular": "0.15", "shininess": "0.2"},
    )

    worldbodies = root.findall("worldbody")
    wb = worldbodies[0]

    # Fix pelvis to world (remove floating_base_joint) to match fixed-base G1-D painting setup
    pelvis = wb.find("body[@name='pelvis']")
    assert pelvis is not None
    pelvis.attrib["pos"] = f"0 0 {PELVIS_WORLD_Z}"
    fb = pelvis.find("freejoint")
    if fb is not None:
        pelvis.remove(fb)

    # Add head camera on torso_link looking down at the table, paper, and palette
    torso = pelvis.find(".//body[@name='torso_link']")
    assert torso is not None
    ET.SubElement(
        torso,
        "camera",
        {
            "name": "head_camera",
            "pos": "0.075 -0.04 0.395",
            "xyaxes": "-0.18 -0.984 0 0.795 -0.145 0.588",
            "fovy": "62",
        },
    )

    # Replace rubber hands with Dex1 grippers (+ brush on right wrist), or Dex3 hands (+ pen)
    dex3_src = ET.parse(G1_DEX3_MJCF_SRC).getroot() if hand == "dex3" else None
    for side in ("left", "right"):
        wrist = pelvis.find(f".//body[@name='{side}_wrist_yaw_link']")
        assert wrist is not None
        if dex3_src is not None:
            _dex3_mjcf_graft(wrist, side, dex3_src)
            if side == "right":
                wrist.append(_pen_mjcf_body())
            continue
        # Update wrist_yaw_link inertial to original URDF wrist_yaw_link (without rubber hand lumped in)
        inertial = wrist.find("inertial")
        if inertial is not None:
            y_sign = 1.0 if side == "left" else -1.0
            inertial.attrib = {
                "pos": f"0.0220038 {y_sign * -0.00049485} 0.0005386",
                "mass": "0.0845765",
                "diaginertia": "5.97e-05 4.93e-05 3.93e-05",
            }
        for geom in list(wrist.findall("geom")):
            if "rubber_hand" in geom.attrib.get("mesh", ""):
                wrist.remove(geom)
        for child in _dex1_mjcf_children(side, with_brush=(side == "right")):
            wrist.append(child)

    # Replace <position> actuators with <motor> torque actuators so we run real LowCmd PD + tau feedforward!
    actuator = root.find("actuator")
    assert actuator is not None
    joint_names = [a.attrib["joint"] for a in list(actuator)]
    actuator.clear()
    for jname in joint_names:
        ET.SubElement(actuator, "motor", {"name": jname, "joint": jname, "gear": "1"})
    for side in ("left", "right"):
        hand_joints = DEX3_JOINT_NAMES[side] if hand == "dex3" else [f"{side}_dex1_finger_joint_{i}" for i in (1, 2)]
        for jname in hand_joints:
            ET.SubElement(actuator, "motor", {"name": jname, "joint": jname, "gear": "1"})

    # Remove keyframe from g1_body29.xml (since qpos size changed after removing freejoint & adding Dex1)
    for kf in list(root.findall("keyframe")):
        root.remove(kf)

    station_body = _station_body(PELVIS_WORLD_Z)
    wb.append(station_body)
    ET.SubElement(
        wb,
        "light",
        {"pos": "0.4 -0.4 2.2", "dir": "-0.1 0.2 -1", "diffuse": "0.7 0.7 0.7", "specular": "0.3 0.3 0.3"},
    )

    ET.indent(tree, space="  ")
    mjcf_path = MODELS_DIR / ("scene_g1_pen.xml" if hand == "dex3" else "scene_g1_paint.xml")
    tree.write(mjcf_path, encoding="utf-8", xml_declaration=True)
    return mjcf_path


WBC_ROOT = Path(os.environ.get("GR00T_WBC_ROOT", Path.home() / "work/GR00T-WholeBodyControl"))
WBC_MODEL_DIR = WBC_ROOT / "decoupled_wbc/control/robot_model/model_data/g1"
# World height of the layout origin for the standing robot. The standing pelvis is near 0.747 m and
# the tool sits about 12 mm lower than the rigid model says (measured with wbc/measure_sway.py).
WBC_LAYOUT_BASE_Z = 0.735
# The far paper corners are at the edge of reach, and the standing robot leans back up to
# 20 mm when the arm reaches out. So it stands this much closer to the paper than the
# fixed-base layout says. With it, the base may still move 45 mm back or 25 mm forward.
WBC_STAND_CLOSER_M = 0.035


def build_wbc_scene() -> Path:
    """Decoupled-WBC G1 (floating base, Dex3) + welded spring pen + paper, for the standing demo."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not (MODELS_DIR / "canvas_blank.png").is_file():
        build_mjcf("dex3")  # writes the blank canvas texture
    robot = ET.parse(WBC_MODEL_DIR / "g1_29dof_with_hand.xml")
    robot.getroot().find("compiler").attrib["meshdir"] = str(WBC_MODEL_DIR / "meshes")
    wrist = robot.getroot().find(".//body[@name='right_wrist_yaw_link']")
    wrist.append(_pen_mjcf_body(**WBC_PEN_SPRING))
    robot_path = MODELS_DIR / "wbc_g1_pen.xml"
    robot.write(robot_path, encoding="utf-8", xml_declaration=True)

    scene = ET.parse(WBC_MODEL_DIR / "scene_43dof.xml")
    root = scene.getroot()
    root.find("include").attrib["file"] = robot_path.name
    asset = root.find("asset")
    ET.SubElement(asset, "texture", {"name": "canvas_tex", "type": "2d", "file": str(MODELS_DIR / "canvas_blank.png")})
    ET.SubElement(asset, "material", {"name": "canvas_mat", "texture": "canvas_tex", "texuniform": "false"})
    ET.SubElement(asset, "material", {"name": "wood_table", "rgba": "0.46 0.34 0.23 1"})
    write_tag_sheets(MODELS_DIR)
    for name in TAG_SHEETS:
        ET.SubElement(asset, "texture", {"name": f"tag_sheet_{name}_tex", "type": "2d", "file": str(MODELS_DIR / f"tag_sheet_{name}.png")})
        ET.SubElement(asset, "material", {"name": f"tag_sheet_{name}_mat", "texture": f"tag_sheet_{name}_tex", "texuniform": "false"})
    # Head camera. The host sets its pose from the URDF (d435_link); see run_wbc_host.py.
    ET.SubElement(robot.getroot().find(".//body[@name='torso_link']"), "camera",
                  {"name": "head_camera", "pos": "0.058 0.018 0.42", "fovy": str(HEAD_CAMERA["fovy_deg"])})
    robot.write(robot_path, encoding="utf-8", xml_declaration=True)
    ET.SubElement(root.find("visual"), "quality", {"offsamples": "4"})
    root.find("visual").find("global").attrib.update(offwidth="1920", offheight="1080")
    station = _station_body(WBC_LAYOUT_BASE_Z, pen_only=True)
    # A mocap body: the host puts the table in front of the robot once the robot stands,
    # because the robot takes a few steps when the support band is released.
    station.attrib["mocap"] = "true"
    # Until then it is far below the floor. At the world origin its paper slab was in the way of
    # the pen: the arm hit it on the way from the start posture to the rest posture.
    station.attrib["pos"] = "0 0 -5"
    root.find("worldbody").append(station)
    scene_path = MODELS_DIR / "wbc_scene_pen.xml"
    scene.write(scene_path, encoding="utf-8", xml_declaration=True)
    return scene_path


def build_all(hand: str = "dex1") -> tuple[Path, Path]:
    if hand not in ("dex1", "dex3"):
        raise ValueError("hand must be dex1 or dex3")
    return build_urdf(hand), build_mjcf(hand)


if __name__ == "__main__":
    urdf_p, mjcf_p = build_all()
    print(f"Generated URDF: {urdf_p}")
    print(f"Generated MJCF: {mjcf_p}")
