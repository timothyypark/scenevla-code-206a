/* Copyright (c) 2026, C.K. Wolfe. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 * Single-vehicle CPU implementation of the frozen numerical motor plant.
 * State: position[3], velocity[3], row-major R[9], body_rate[3], time,
 * rotor_speed[4], specific_force_body[3], wind_world[3].
 * Parameters: mass,I[3],roll_arm,pitch_arm,kf,ctau,tau_up,tau_down,Jr,
 * horizontal_drag,vertical_drag,roll_scale,pitch_scale,gravity,yaw_signs[4],
 * yaw_drag_per_s.
 */
#include <math.h>

void motor_step(double *s, const double *target, const double *p, double dt)
{
    double force[4], rotor_momentum = 0, rotor_torque = 0;
    for (int i = 0; i < 4; i++) {
        const double old = s[19+i];
        const double tau = target[i] >= old ? p[8] : p[9];
        s[19+i] += (1 - exp(-dt / tau)) * (target[i] - old);
        force[i] = p[6] * s[19+i] * s[19+i];
        rotor_momentum += s[19+i] * p[16+i] * p[10];
        rotor_torque += ((s[19+i] - old) / dt) * p[16+i] * p[10];
    }
    double torque[3] = {
        (force[0]-force[1]-force[2]+force[3]) * p[4] * p[13],
        -(force[0]+force[1]-force[2]-force[3]) * p[5] * p[14],
        rotor_torque
    };
    for (int i = 0; i < 4; i++) torque[2] += force[i] * p[16+i] * p[7];
    torque[2] -= p[20] * p[3] * s[17];
    double momentum[3] = {s[15]*p[1], s[16]*p[2], s[17]*p[3]-rotor_momentum};
    double cross[3] = {
        s[16]*momentum[2]-s[17]*momentum[1],
        s[17]*momentum[0]-s[15]*momentum[2],
        s[15]*momentum[1]-s[16]*momentum[0]
    };
    double vector[3], theta2 = 0;
    for (int i = 0; i < 3; i++) {
        double old = s[15+i];
        s[15+i] += dt * (torque[i]-cross[i]) / p[1+i];
        vector[i] = (old+s[15+i]) * 0.5 * dt;
        theta2 += vector[i] * vector[i];
    }
    double theta = sqrt(theta2), denominator = fmax(theta, 1e-12);
    double x = vector[0]/denominator, y = vector[1]/denominator, z = vector[2]/denominator;
    double skew[9] = {0,-z,y,z,0,-x,-y,x,0}, increment[9], rotation[9];
    double sine = sin(theta), cosine = 1-cos(theta);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        double square = 0;
        for (int k = 0; k < 3; k++) square += skew[3*i+k] * skew[3*k+j];
        increment[3*i+j] = (i == j) + sine * skew[3*i+j] + cosine * square;
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        rotation[3*i+j] = 0;
        for (int k = 0; k < 3; k++) rotation[3*i+j] += s[6+3*i+k] * increment[3*k+j];
    }
    for (int i = 0; i < 9; i++) s[6+i] = rotation[i];
    for (int i = 0; i < 3; i++) {
        double velocity_body = 0;
        for (int j = 0; j < 3; j++) velocity_body += rotation[3*j+i] * (s[3+j]-s[26+j]);
        s[23+i] = -velocity_body * (i == 2 ? p[12] : p[11]);
    }
    s[25] += (force[0]+force[1]+force[2]+force[3]) / p[0];
    for (int i = 0; i < 3; i++) {
        double acceleration = i == 2 ? -p[15] : 0;
        for (int j = 0; j < 3; j++) acceleration += rotation[3*i+j] * s[23+j];
        s[3+i] += dt * acceleration;
        s[i] += dt * s[3+i];
    }
    s[18] += dt;
}
