#include <math.h>

enum { BODY_WIDTH = 18, POINT_WIDTH = 4 };

static inline double dot3(const double *a, const double *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double torso_height(int chain_count, const double *q, const double *gravity,
                    const int *body_start, const int *point_start, const int *body_joints,
                    const double *bodies, const double *points) {
    const double magnitude = sqrt(dot3(gravity, gravity));
    if (!(magnitude > 0.0)) {
        return NAN;
    }
    const double down[3] = {
        gravity[0] / magnitude, gravity[1] / magnitude, gravity[2] / magnitude,
    };
    double deepest = -INFINITY;
    for (int chain = 0; chain < chain_count; ++chain) {
        double local_down[3] = {down[0], down[1], down[2]};
        double origin_depth = 0.0;
        // Project gravity into each link frame, leaving the contact points in that frame.
        for (int body = body_start[chain]; body < body_start[chain + 1]; ++body) {
            const double *offset = bodies + BODY_WIDTH * body;
            const double *rotation_t = offset + 3;
            const double *axis = rotation_t + 9;
            const double *pivot = axis + 3;
            origin_depth += dot3(offset, local_down);
            const double fixed_down[3] = {
                dot3(rotation_t, local_down), dot3(rotation_t + 3, local_down), dot3(rotation_t + 6, local_down),
            };
            const int joint = body_joints[body];
            if (joint < 0) {
                local_down[0] = fixed_down[0];
                local_down[1] = fixed_down[1];
                local_down[2] = fixed_down[2];
                continue;
            }

            const double c = cos(q[joint]), s = sin(q[joint]);
            const double x = fixed_down[0], y = fixed_down[1], z = fixed_down[2];
            const double along = (1.0 - c) * dot3(axis, fixed_down);
            local_down[0] = c * x - s * (axis[1] * z - axis[2] * y) + along * axis[0];
            local_down[1] = c * y - s * (axis[2] * x - axis[0] * z) + along * axis[1];
            local_down[2] = c * z - s * (axis[0] * y - axis[1] * x) + along * axis[2];
            const double shift[3] = {x - local_down[0], y - local_down[1], z - local_down[2]};
            origin_depth += dot3(pivot, shift);
        }

        double local_depth = -INFINITY;
        for (int p = point_start[chain]; p < point_start[chain + 1]; ++p) {
            const double *point = points + POINT_WIDTH * p;
            const double projection = dot3(point, local_down) + point[3];
            if (projection > local_depth) {
                local_depth = projection;
            }
        }
        const double depth = origin_depth + local_depth;
        if (depth > deepest) {
            deepest = depth;
        }
    }
    return deepest;
}
