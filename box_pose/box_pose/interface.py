"""Box(estimator) → luco_interfaces 메시지 변환. node.py 가 사용."""
from geometry_msgs.msg import Point, Vector3
from luco_interfaces.msg import BoxPose

from .box_fit import corners, is_square


def box_to_msg(box, floor_z, sym90_tol):
    """estimator.Box → luco_interfaces/BoxPose."""
    spec = box.spec
    msg = BoxPose(class_name=spec.name, class_id=int(box.class_id))
    msg.x, msg.y, msg.th = (float(v) for v in box.beta[:3])
    msg.z = float(floor_z + spec.H / 2)
    msg.ambiguous_90 = bool(is_square(spec, sym90_tol))
    msg.size = Vector3(x=float(spec.L), y=float(spec.W), z=float(spec.H))
    msg.corners = [Point(x=float(a), y=float(b), z=float(c))
                   for a, b, c in corners(box.beta, spec, floor_z)]
    msg.score, msg.rms = float(box.score), float(box.rms)
    msg.n_points, msg.ok, msg.reason = int(box.n_points), bool(box.ok), box.reason
    return msg
