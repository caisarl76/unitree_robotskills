"""Unit tests for Phase 0 safety guards and URDF/MJCF FK & gravity agreement."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import pinocchio as pin

from skills.g1d_draw.mujoco_sim.build_assets import (
    LEFT_TOOL_TRANSFORM,
    PELVIS_WORLD_Z,
    PEN_TOOL_TRANSFORM,
    REPO_ROOT,
    RIGHT_TOOL_TRANSFORM,
    build_all,
)
from skills.g1d_draw.mujoco_sim.run_painting_demo import WORKSPACE_MARKER, _prepare_clean_workspace, score_coverage
from skills.g1d_draw.src.kinematics import ARM_JOINT_NAMES, PinocchioKinematics


class TestPhase0SafetyAndModels(unittest.TestCase):
    def test_workspace_guard_refuses_repo_root_and_unmarked_dirs(self):
        with self.assertRaises(ValueError):
            _prepare_clean_workspace(REPO_ROOT)
        with self.assertRaises(ValueError):
            _prepare_clean_workspace(REPO_ROOT / "skills/g1d_draw")

        with tempfile.TemporaryDirectory() as tmp:
            unmarked = Path(tmp) / "unmarked"
            unmarked.mkdir()
            sentinel = unmarked / "keep_me.txt"
            sentinel.write_text("important", encoding="utf-8")
            with self.assertRaises(ValueError):
                _prepare_clean_workspace(unmarked)
            self.assertTrue(sentinel.is_file())

            managed = Path(tmp) / "managed"
            _prepare_clean_workspace(managed)
            self.assertTrue((managed / WORKSPACE_MARKER).is_file())
            (managed / "artifact.txt").write_text("temp", encoding="utf-8")
            _prepare_clean_workspace(managed)
            self.assertTrue((managed / WORKSPACE_MARKER).is_file())
            self.assertFalse((managed / "artifact.txt").exists())

    def test_urdf_mjcf_fk_and_gravity_agreement(self):
        for hand, tool in (("dex1", RIGHT_TOOL_TRANSFORM), ("dex3", PEN_TOOL_TRANSFORM)):
            with self.subTest(hand=hand):
                self._check_fk_and_gravity(hand, tool)

    @staticmethod
    def _kinematics(urdf_path, right_tool):
        pin_model = pin.buildModelFromUrdf(str(urdf_path))
        ref = {n: 0.0 for n in pin_model.names[1:] if n not in ARM_JOINT_NAMES}
        return PinocchioKinematics(
            {
                "model": {
                    "urdf": str(urdf_path),
                    "left_frame": "left_wrist_yaw_link",
                    "right_frame": "right_wrist_yaw_link",
                    "left_tool_transform": LEFT_TOOL_TRANSFORM,
                    "right_tool_transform": right_tool,
                    "reference_positions": ref,
                }
            }
        )

    def test_shift_base_keeps_the_tool_on_the_paper(self):
        """Base tracking: after the base moves 25 mm and turns 5 degrees, the arm puts the tool back."""
        from skills.g1d_draw.src.postures import default_work_q14

        kin = self._kinematics(build_all("dex3")[0], PEN_TOOL_TRANSFORM)
        q14 = np.asarray(default_work_q14(), dtype=float)
        delta = pin.exp6(np.array([0.02, -0.015, 0.005, 0.02, -0.02, np.radians(5)])).homogeneous
        shifted, left_over = kin.shift_base(q14, delta, "right")
        self.assertLess(left_over, 1e-4)
        self.assertLess(float(np.abs(kin.fk(shifted, "right") - delta @ kin.fk(q14, "right")).max()), 1e-4)
        np.testing.assert_array_equal(shifted[:7], q14[:7])  # the other arm does not move
        back, _ = kin.shift_base(shifted, np.linalg.inv(delta), "right")
        self.assertLess(float(np.abs(kin.fk(back, "right") - kin.fk(q14, "right")).max()), 1e-4)
        self.assertLess(float(np.abs(back - q14).max()), 0.02)  # the round trip adds almost no elbow swing

    def _check_fk_and_gravity(self, hand, right_tool):
        urdf_path, mjcf_path = build_all(hand)
        kin = self._kinematics(urdf_path, right_tool)
        mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        mj_data = mujoco.MjData(mj_model)

        rng = np.random.default_rng(42)
        qpos_adrs = [mj_model.jnt_qposadr[mj_model.joint(n).id] for n in ARM_JOINT_NAMES]
        dof_adrs = [mj_model.jnt_dofadr[mj_model.joint(n).id] for n in ARM_JOINT_NAMES]
        tip_site_id = mj_model.site("brush_tip").id

        for _ in range(50):
            q14 = rng.uniform(kin.lower * 0.8, kin.upper * 0.8)
            for adr, val in zip(qpos_adrs, q14, strict=True):
                mj_data.qpos[adr] = val
            mj_data.qvel[:] = 0.0
            mujoco.mj_forward(mj_model, mj_data)

            pin_tip = kin.fk(q14, "right")[:3, 3] + np.array([0.0, 0.0, PELVIS_WORLD_Z])
            mj_tip = mj_data.site_xpos[tip_site_id]
            self.assertLess(float(np.max(np.abs(pin_tip - mj_tip))), 1e-6)

            pin_grav = kin.gravity(q14)
            mj_grav = np.array([mj_data.qfrc_bias[d] for d in dof_adrs])
            self.assertLess(float(np.max(np.abs(pin_grav - mj_grav))), 0.1)

    def test_tag_pose_survey_and_known_camera_pose(self):
        """A picture of two A4 tag sheets, one of them misplaced, from a known camera pose:
        the survey finds the misplacement (0.3 mm, 1 mrad) and the pose puts the paper centre right (0.5 mm)."""
        import cv2

        from skills.g1d_draw.mujoco_sim import build_assets as layout
        from skills.g1d_draw.src import tag_pose

        matrix = layout.head_camera_matrix()
        camera_in_torso = np.eye(4)
        camera_in_torso[:3, :3] = pin.rpy.rpyToMatrix(0.0, 0.83, 0.0) @ np.array(layout.D435_OPTICAL_IN_LINK)
        camera_in_torso[:3, 3] = [0.058, 0.018, 0.43]
        torso = pin.exp6(np.array([-0.04, 0.01, 0.05, 0.02, 0.06, -0.04])).homogeneous  # torso in the station frame
        station_in_camera = np.linalg.inv(torso @ camera_in_torso)
        moved = {"far": np.eye(4), "left": pin.exp6(np.array([0.004, -0.003, 0.0, 0.0, 0.0, 0.02])).homogeneous}
        size = (layout.HEAD_CAMERA["width"], layout.HEAD_CAMERA["height"])
        view = np.full(size[::-1], 120, dtype=np.uint8)
        metre = 0.0254 / layout.TAG_PRINT_DPI
        for name, spec in layout.TAG_SHEETS.items():
            sheet = layout.tag_sheet_image(name)
            height, width = sheet.shape
            (u0, v0) = spec["origin_uv"]
            corners = np.array([[*layout.uv_to_pelvis_xyz(u0 + x * metre, v0 + y * metre)[:2], layout.TAG_SHEET_PELVIS_Z, 1.0]
                                for x, y in ((0, 0), (width, 0), (width, height), (0, height))])
            pixels = (matrix @ (station_in_camera @ moved[name] @ corners.T)[:3]).T
            pixels = (pixels[:, :2] / pixels[:, 2:]).astype(np.float32)
            source = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32) - 0.5
            warp = cv2.getPerspectiveTransform(source, pixels)
            mask = cv2.warpPerspective(np.full_like(sheet, 255), warp, size)
            view = np.where(mask > 127, cv2.warpPerspective(sheet, warp, size, flags=cv2.INTER_AREA), view)
        found = tag_pose.detect(view, tag_pose.make_detector())
        sheets = layout.tag_sheets_layout()
        tags, placement = tag_pose.survey([found], matrix, sheets, "far")
        centre = np.r_[np.mean(list(sheets["left"].values()), axis=(0, 1)), 1.0]
        self.assertLess(float(np.abs(placement["left"][:2] - ((moved["left"] @ centre)[:2] - centre[:2])).max()), 3e-4)
        self.assertLess(abs(placement["left"][2] - 0.02), 1e-3)
        pose = tag_pose.torso_in_station(found, matrix, tags, camera_in_torso)
        self.assertIsNotNone(pose)
        self.assertGreaterEqual(pose[1], 10)
        # What matters is where the pen ends up: the error at the paper centre, not at the torso
        # origin 0.6 m away (a small tilt error moves that by more).
        paper = np.linalg.inv(torso) @ np.r_[layout.PAPER_CENTER_PELVIS, 1.0]
        # One image has a corner bias of about 0.4 pixel: 0.3 mm on the table, 0.4 mm in height seen here.
        miss = ((pose[0] - torso) @ paper)[:3]
        self.assertLess(float(np.linalg.norm(miss[:2])), 5e-4)
        self.assertLess(abs(float(miss[2])), 1e-3)
        self.assertLess(float(np.linalg.norm(pin.log3(torso[:3, :3].T @ pose[0][:3, :3]))), 2e-3)
        # Without the survey the misplaced sheet does not fit: no pose.
        self.assertIsNone(tag_pose.torso_in_station(found, matrix, {i: q for s in sheets.values() for i, q in s.items()}, camera_in_torso))

    def test_coverage_score_detects_gap_and_overshoot(self):
        strokes = {"strokes": [{"id": "a", "color": "ink", "points_uv_m": [[0.0, 0.0], [0.1, 0.0]]}]}
        full = [(u, 0.0, "ink") for u in np.arange(0.0, 0.1001, 0.0005)]
        self.assertTrue(score_coverage(strokes, full)["ok"])
        self.assertIn("a", score_coverage(strokes, full[:120])["strokes_below_minimum"])  # 40 mm gap
        self.assertFalse(score_coverage(strokes, full + [(0.11, 0.0, "ink")])["ok"])  # 10 mm overshoot


    def test_wbc_goal_encoding(self):
        import msgpack

        from skills.g1d_draw.src.g1_wbc import WBC_UPPER_BODY_JOINTS, pack_goal

        self.assertEqual(len(WBC_UPPER_BODY_JOINTS), 28)
        self.assertEqual(len(set(WBC_UPPER_BODY_JOINTS)), 28)
        pose = np.linspace(-1.0, 1.0, 28)
        goal = msgpack.unpackb(pack_goal(pose, 12.5), strict_map_key=False)
        array = goal["target_upper_body_pose"]  # what msgpack_numpy.decode reads
        self.assertIs(array[b"nd"], True)
        decoded = np.frombuffer(array[b"data"], dtype=np.dtype(array[b"type"])).reshape(array[b"shape"])
        np.testing.assert_array_equal(decoded, pose)
        self.assertEqual(goal["target_time"], 12.5)


if __name__ == "__main__":
    unittest.main()
