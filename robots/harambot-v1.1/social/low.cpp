#define GL_SILENCE_DEPRECATION
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl.h>
#include <OpenGL/glext.h>
#include <cmath>
#include <vector>
#include <cstdio>
static int S;
struct Shape{GLuint buf,idx;int count;};
static std::vector<Shape> meshes;
extern "C" int init(int size){
 S=size;
 CGLPixelFormatAttribute attrs[]={kCGLPFAAccelerated,kCGLPFAAllowOfflineRenderers,(CGLPixelFormatAttribute)0};
 CGLPixelFormatObj fmt;GLint n;CGLContextObj ctx;
 if(CGLChoosePixelFormat(attrs,&fmt,&n)||!n)return 1;
 if(CGLCreateContext(fmt,NULL,&ctx)||CGLSetCurrentContext(ctx))return 2;
 GLuint fb,rb[2];glGenFramebuffersEXT(1,&fb);glBindFramebufferEXT(GL_FRAMEBUFFER_EXT,fb);
 glGenRenderbuffersEXT(2,rb);
 for(int i=0;i<2;i++){
 glBindRenderbufferEXT(GL_RENDERBUFFER_EXT,rb[i]);
 glRenderbufferStorageEXT(GL_RENDERBUFFER_EXT,i?GL_DEPTH_COMPONENT24:GL_RGBA8,S,S);
 glFramebufferRenderbufferEXT(GL_FRAMEBUFFER_EXT,i?GL_DEPTH_ATTACHMENT_EXT:GL_COLOR_ATTACHMENT0_EXT,GL_RENDERBUFFER_EXT,rb[i]);
 }
 if(glCheckFramebufferStatusEXT(GL_FRAMEBUFFER_EXT)!=GL_FRAMEBUFFER_COMPLETE_EXT)return 3;
 glViewport(0,0,S,S); glEnable(GL_DEPTH_TEST); glEnable(GL_NORMALIZE);
 glEnable(GL_COLOR_MATERIAL);glColorMaterial(GL_FRONT_AND_BACK,GL_AMBIENT_AND_DIFFUSE);
 glLightModeli(GL_LIGHT_MODEL_TWO_SIDE,GL_TRUE);
 glEnable(GL_LIGHT0);glEnable(GL_LIGHT1);glEnable(GL_LIGHT2);
 GLfloat ambient[]={.41f,.42f,.47f,1},main[]={.63f,.60f,.53f,1},rim[]={.48f,.61f,.80f,1},fill[]={.20f,.19f,.17f,1};
 glLightModelfv(GL_LIGHT_MODEL_AMBIENT,ambient);
 glLightfv(GL_LIGHT0,GL_DIFFUSE,main);glLightfv(GL_LIGHT1,GL_DIFFUSE,rim);glLightfv(GL_LIGHT2,GL_DIFFUSE,fill);
 GLfloat spec[]={.13f,.13f,.14f,1};
 glMaterialfv(GL_FRONT_AND_BACK,GL_SPECULAR,spec);glMaterialf(GL_FRONT_AND_BACK,GL_SHININESS,39);
 return glGetError();
}
extern "C" void add(int v,float *data,int n,unsigned *idx){
 Shape s;s.count=n;glGenBuffers(1,&s.buf);glGenBuffers(1,&s.idx);
 glBindBuffer(GL_ARRAY_BUFFER,s.buf);glBufferData(GL_ARRAY_BUFFER,v*36,data,GL_STATIC_DRAW);
 glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,s.idx);glBufferData(GL_ELEMENT_ARRAY_BUFFER,n*4,idx,GL_STATIC_DRAW);meshes.push_back(s);
}
extern "C" void render(float *cam,int count,float *transform,int *idx,unsigned char *pixels,int crowd){
 glClearColor(.09,.12,.18,1);glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
 glMatrixMode(GL_PROJECTION);glLoadIdentity();glMatrixMode(GL_MODELVIEW);glLoadIdentity();
 glDisable(GL_LIGHTING);glDisable(GL_FOG);glDisable(GL_DEPTH_TEST);
 glBegin(GL_QUADS);
 glColor3f(.30,.46,.64);glVertex2f(-1,-1);glVertex2f(1,-1);
 glColor3f(.027,.046,.097);glVertex2f(1,1);glVertex2f(-1,1);glEnd();
 glEnable(GL_DEPTH_TEST);
 GLfloat a[]={-.5f,.8f,.9f,0},b[]={.5f,.8f,-.5f,0},c[]={.65f,.2f,1.f,0};
 glLightfv(GL_LIGHT0,GL_POSITION,a);glLightfv(GL_LIGHT1,GL_POSITION,b);glLightfv(GL_LIGHT2,GL_POSITION,c);
 glMatrixMode(GL_PROJECTION);glLoadIdentity();
 float d=cam[0],h=.00592426f/cam[6];
 glFrustum(-h,h,-h,h,.02,180);
 glMatrixMode(GL_MODELVIEW);glLoadIdentity();glTranslatef(0,0,-d);
 glRotatef(cam[2]-90,1,0,0);glRotatef(cam[1],0,0,1);glTranslatef(-cam[3],-cam[4],-cam[5]);
 if(crowd){
 GLfloat haze[]={.17f,.25f,.37f,1};
 glEnable(GL_FOG);glFogfv(GL_FOG_COLOR,haze);glFogi(GL_FOG_MODE,GL_LINEAR);
 glFogf(GL_FOG_START,d+.18);glFogf(GL_FOG_END,d+6.6);
 glColor3f(.083,.138,.212);glBegin(GL_QUADS);glVertex3f(-50,-50,0);glVertex3f(50,-50,0);glVertex3f(50,50,0);glVertex3f(-50,50,0);glEnd();
 glColor3f(.20,.29,.395);glBegin(GL_LINES);
 for(int i=-45;i<=45;i++){float k=(i+.5f)*.55f;glVertex3f(k,-24,.0005);glVertex3f(k,24,.0005);glVertex3f(-24,k,.0005);glVertex3f(24,k,.0005);}
 glEnd();
 glColor3f(.065,.102,.164);
 for(int i=0;i<count;i+=20){
 auto t=transform+i*16;glBegin(GL_TRIANGLE_FAN);for(int j=0;j<20;j++){float ang=6.283185f*j/20;glVertex3f(t[12]+.178f*cosf(ang),t[13]+.119f*sinf(ang),.001);}glEnd();}
 glColor3f(.041,.068,.121);
 for(int i=0;i<count;i+=20){
 auto t=transform+i*16;glBegin(GL_TRIANGLE_FAN);for(int j=0;j<20;j++){float ang=6.283185f*j/20;glVertex3f(t[12]+.13f*cosf(ang),t[13]+.087f*sinf(ang),.002);}glEnd();}
 }
 if(crowd){
 glEnableClientState(GL_VERTEX_ARRAY);glPushMatrix();
 float shadow[]={1,0,0,0,0,1,0,0,.61f,-.79f,0,0,0,0,.003,1};
 glMultMatrixf(shadow);
 for(int i=0;i<count;i++){
 auto s=meshes[idx[i]];glPushMatrix();glMultMatrixf(transform+i*16);
 glBindBuffer(GL_ARRAY_BUFFER,s.buf);glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,s.idx);
 glVertexPointer(3,GL_FLOAT,36,0);
 glDrawElements(GL_TRIANGLES,s.count,GL_UNSIGNED_INT,0);glPopMatrix();}
 glPopMatrix();}
 glEnable(GL_LIGHTING);
 glEnableClientState(GL_VERTEX_ARRAY);glEnableClientState(GL_NORMAL_ARRAY);glEnableClientState(GL_COLOR_ARRAY);
 for(int i=0;i<count;i++){
 auto s=meshes[idx[i]];glPushMatrix();glMultMatrixf(transform+i*16);
 glBindBuffer(GL_ARRAY_BUFFER,s.buf);glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,s.idx);
 glVertexPointer(3,GL_FLOAT,36,0);glNormalPointer(GL_FLOAT,36,(void*)12);glColorPointer(3,GL_FLOAT,36,(void*)24);
 glDrawElements(GL_TRIANGLES,s.count,GL_UNSIGNED_INT,0);glPopMatrix();}
 glDisableClientState(GL_VERTEX_ARRAY);glDisableClientState(GL_NORMAL_ARRAY);glDisableClientState(GL_COLOR_ARRAY);
 glReadPixels(0,0,S,S,GL_RGB,GL_UNSIGNED_BYTE,pixels);
}

extern "C" void depth(float* p){glReadPixels(0,0,S,S,GL_DEPTH_COMPONENT,GL_FLOAT,p);}
