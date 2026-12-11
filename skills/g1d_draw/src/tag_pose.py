"""Torso pose in the station frame from one head-camera image of AprilTag sheets on the table.

The standing robot drifts over the floor. `device.wbc.base_tracking` needs the pose of the
torso in the station frame; this module gets it from the head camera. The tags are on A4
sheets that lie flat on the table. Their corner positions in the station frame are known
only roughly, because the sheets are placed by hand. `survey` measures where the sheets
really are; after that `torso_in_station` uses all tags in view as one rigid board.

Frames: the camera frame is the OpenCV optical frame (x right, y down, z forward).
Tag corners: 4x3 arrays in the order of the tag image (top-left, top-right, bottom-right,
bottom-left). All corners have the same z (the table).
"""

from __future__ import annotations

import cv2
import numpy as np

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def make_detector():
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # corners to about 0.1 pixel
    return cv2.aruco.ArucoDetector(DICTIONARY, parameters)


def detect(gray, detector) -> dict:
    """{tag id: 4x2 corner pixels} of every tag in the image."""
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(tag_id): quad.reshape(4, 2).astype(np.float64) for quad, tag_id in zip(corners, ids.ravel(), strict=True)}


def camera_pose(found, camera_matrix, tag_corners, *, dist_coeffs=None, min_tags=3, max_rms_px=1.0,
                max_corner_px=2.0):
    """(4x4 station frame in the camera frame, tags used, reprojection rms in pixels) or None.

    A tag with a corner more than `max_corner_px` off the common fit is dropped (the hand
    often hides part of a tag, which moves its corners) and the pose is fitted again.
    None means: too few good tags in view, or the corners do not fit one pose (a sheet has
    moved, a reflection).
    """
    ids = [tag_id for tag_id in found if tag_id in tag_corners]
    for final in (False, True):
        if len(ids) < min_tags:
            return None
        image = np.concatenate([found[tag_id] for tag_id in ids])
        board = np.concatenate([tag_corners[tag_id] for tag_id in ids]).astype(np.float64)
        plane_z = float(board[0, 2])
        flat = board - [0.0, 0.0, plane_z]  # IPPE wants the plane at z = 0
        ok, rvec, tvec = cv2.solvePnP(flat, image, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(flat, image, camera_matrix, dist_coeffs, rvec, tvec)
        projected, _ = cv2.projectPoints(flat, rvec, tvec, camera_matrix, dist_coeffs)
        miss = np.linalg.norm(projected.reshape(-1, 2) - image, axis=1)
        good = miss.reshape(-1, 4).max(axis=1) <= max_corner_px
        if final or good.all():
            break
        ids = [tag_id for tag_id, keep in zip(ids, good, strict=True) if keep]
    rms = float(np.sqrt(np.mean(miss**2)))
    if rms > max_rms_px:
        return None
    station_in_camera = np.eye(4)
    station_in_camera[:3, :3] = cv2.Rodrigues(rvec)[0]
    station_in_camera[:3, 3] = tvec.ravel() - station_in_camera[:3, :3] @ [0.0, 0.0, plane_z]
    return station_in_camera, len(ids), rms


def torso_in_station(found, camera_matrix, tag_corners, camera_in_torso, **limits):
    """(4x4 torso pose in the station frame, tags used, rms pixels) or None. Send no pose on None."""
    pose = camera_pose(found, camera_matrix, tag_corners, **limits)
    if pose is None:
        return None
    return np.linalg.inv(pose[0]) @ np.linalg.inv(camera_in_torso), pose[1], pose[2]


def survey(frames, camera_matrix, sheets, reference, *, dist_coeffs=None, min_tags=2):
    """Measure where the hand-placed sheets really are. Call it once, with the arms out of the view.

    `frames`: detections (from `detect`) of a few images. `sheets`: {name: {tag id: 4x3 nominal
    corners}}. The reference sheet keeps its nominal place: it defines the station frame.
    Every other sheet is moved in the table plane (shift and turn) to where the camera sees it.
    Returns ({tag id: 4x3 corners}, {sheet: (dx m, dy m, turn rad)}). A sheet with fewer than
    `min_tags` tags in view is left out of both.
    """
    plane_z = float(next(iter(sheets[reference].values()))[0, 2])
    seen = {}
    for found in frames:
        pose = camera_pose(found, camera_matrix, sheets[reference], dist_coeffs=dist_coeffs, min_tags=min_tags)
        if pose is None:
            continue
        camera = np.linalg.inv(pose[0])  # camera in the station frame
        for tag_id, quad in found.items():
            rays = cv2.undistortPoints(quad.reshape(-1, 1, 2), camera_matrix, dist_coeffs).reshape(-1, 2)
            rays = np.c_[rays, np.ones(len(rays))] @ camera[:3, :3].T
            on_table = camera[:3, 3] + rays * ((plane_z - camera[2, 3]) / rays[:, 2])[:, None]
            seen.setdefault(tag_id, []).append(on_table[:, :2])
    corners, placement = dict(sheets[reference]), {reference: (0.0, 0.0, 0.0)}
    for name, tags in sheets.items():
        ids = [tag_id for tag_id in tags if tag_id in seen]
        if name == reference or len(ids) < min_tags:
            continue
        nominal = np.concatenate([tags[tag_id][:, :2] for tag_id in ids])
        measured = np.concatenate([np.mean(seen[tag_id], axis=0) for tag_id in ids])
        centre_n, centre_m = nominal.mean(0), measured.mean(0)
        u, _, vt = np.linalg.svd((nominal - centre_n).T @ (measured - centre_m))  # 2D Kabsch
        rotation = vt.T @ np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        for tag_id, quad in tags.items():
            corners[tag_id] = np.c_[(quad[:, :2] - centre_n) @ rotation.T + centre_m, quad[:, 2]]
        sheet_centre = np.mean([quad[:, :2] for quad in tags.values()], axis=(0, 1))
        shift = (sheet_centre - centre_n) @ rotation.T + centre_m - sheet_centre
        placement[name] = (float(shift[0]), float(shift[1]), float(np.arctan2(rotation[1, 0], rotation[0, 0])))
    return corners, placement
