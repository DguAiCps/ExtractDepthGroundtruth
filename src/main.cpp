#include <iostream>
#include <chrono>
#include <sophus/se3.hpp>
#include <opencv2/opencv.hpp>
#include <pangolin/pangolin.h>
#include <GL/gl.h>

void drawCoordinateAxes() {
    glBegin(GL_LINES);

    // X-axis (Red)
    glColor3f(1.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(1.0f, 0.0f, 0.0f);

    // Y-axis (Green)
    glColor3f(0.0f, 1.0f, 0.0f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, 1.0f, 0.0f);

    // Z-axis (Blue)
    glColor3f(0.0f, 0.0f, 1.0f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, 0.0f, 1.0f);

    glEnd();
}

void drawCube() {
    glColor3f(0.8f, 0.8f, 0.8f);
    glBegin(GL_LINES);

    // Bottom face
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    glVertex3f(-0.5f, 0.5f, -0.5f);
    glVertex3f(-0.5f, 0.5f, -0.5f);
    glVertex3f(-0.5f, -0.5f, -0.5f);

    // Top face
    glVertex3f(-0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, 0.5f);
    glVertex3f(-0.5f, -0.5f, 0.5f);

    // Vertical edges
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(-0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, -0.5f);
    glVertex3f(-0.5f, 0.5f, 0.5f);

    glEnd();
}

int main() {
    std::cout << "Creating Pangolin 3D Display..." << std::endl;

    // Create OpenGL window and context
    pangolin::CreateWindowAndBind("SLAM Practice - 3D Display", 1024, 768);
    glEnable(GL_DEPTH_TEST);

    // Define Projection and initial ModelView matrix
    pangolin::OpenGlRenderState s_cam(
        pangolin::ProjectionMatrix(1024, 768, 500, 500, 512, 389, 0.1, 1000),
        pangolin::ModelViewLookAt(-2, 2, -3, 0, 0, 0, pangolin::AxisY)
    );

    // Create Interactive View in window
    pangolin::View& d_cam = pangolin::CreateDisplay()
                            .SetBounds(0.0, 1.0, 0.0, 1.0, -1024.0f / 768.0f)
                            .SetHandler(new pangolin::Handler3D(s_cam));

    std::cout << "Pangolin window created. Use mouse to interact:" << std::endl;
    std::cout << "- Left click + drag: Rotate view" << std::endl;
    std::cout << "- Right click + drag: Pan view" << std::endl;
    std::cout << "- Scroll wheel: Zoom in/out" << std::endl;
    std::cout << "- Press 'q' or close window to exit" << std::endl;

    while (!pangolin::ShouldQuit()) {
        // Clear screen and activate view to render into
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        d_cam.Activate(s_cam);

        // Render scene
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);

        // Draw coordinate axes
        drawCoordinateAxes();

        // Draw a wireframe cube
        glPushMatrix();
        glTranslatef(1.5f, 0.0f, 0.0f);
        drawCube();
        glPopMatrix();

        // Draw another cube at different position
        glPushMatrix();
        glTranslatef(-1.5f, 1.0f, 0.5f);
        glScalef(0.7f, 0.7f, 0.7f);
        drawCube();
        glPopMatrix();

        // Test Sophus - draw SE3 transformation
        Eigen::Vector3d translation(0.0, -1.5, 0.0);
        auto now = std::chrono::steady_clock::now();
        auto duration = now.time_since_epoch();
        double time_seconds = std::chrono::duration<double>(duration).count();
        Eigen::AngleAxisd rotation(time_seconds * 0.001, Eigen::Vector3d::UnitZ());
        Sophus::SE3d se3_transform(rotation.toRotationMatrix(), translation);

        glPushMatrix();

        // Apply SE3 transformation matrix
        Eigen::Matrix4d transform_matrix = se3_transform.matrix();
        float gl_matrix[16];
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                gl_matrix[i * 4 + j] = transform_matrix(j, i); // Column-major for OpenGL
            }
        }
        glMultMatrixf(gl_matrix);

        // Draw axes to show the transformation
        drawCoordinateAxes();

        glPopMatrix();

        // Swap frames and Process Events
        pangolin::FinishFrame();
    }

    std::cout << "Pangolin window closed. Exiting..." << std::endl;

    return 0;
}
