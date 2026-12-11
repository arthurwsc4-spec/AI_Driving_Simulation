import pygame, math, tensorflow, random
import numpy as np
from keras import layers, models, optimizers
from collections import deque 
#https://www.youtube.com/watch?v=x54ZP7KSMJg    19:18

pygame.init()

#-----------Window--------------------------------
Game_Width, Game_Height = 800, 600
Panel_Height = 150
W, H = Game_Width, Game_Height + Panel_Height
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption('AI Car')
Font = pygame.font.Font(None, 22)


#---Colors--------Red, Green, Blue----------------
Game_Back_Ground = (18, 18, 18)
Panel_Back_Ground = (40, 40, 40)
Car_Color = (200, 0, 0)
Obstacle_Color = (100, 100, 100)
Sensor_Color = (200, 200, 200)
Text_Color = (0, 150, 0)

#--- Car Physics ----------------------------------
Car_Width, Car_Height = 30, 15
Max_Speed = 315.0
Max_Acceleration = 600.0
Brake_Force = 1.0
Friction = 240.0
Max_Steer_Rate = math.radians(160)  #Phisics calculation use radians instead of degrees
Steer_Smoothing = 8.5

# Sensors ----------------------------------------
Max_Sensor_Distance = 200
Sensor_Angles = [-math.pi/3, -math.pi/6, 0.0, math.pi/6, math.pi/3]  #[-60, -30, 0, 30, 90]    How to know the angle?
Sensor_Step = 5                #How precise the rate checking is

# UI Elements ------------------------------------
Steer_Radius = 35
Steer_Center = (Game_Width - 100, Game_Height + Panel_Height // 2)
Pedal_W, Pedal_H = 18, 70
Throttle_Position = (Game_Width - 200, Game_Height + 20)
Brake_Position = (Game_Width - 170, Game_Height + 20)

Steer_Color = (220, 220, 220)
Throttle_Color = (0, 220, 0)
Brake_Color = (220, 50, 50)
Pedal_BackGround = (90, 90, 90)

#AI ----------------------
Input_Dimensions = 6 #how many things the AI will receive to analyse
Action_Dimensions = 5 #possible action the AI is able to take
Steer_Map = [-1.0, -0.5, 0.0, 0.5, 1.0] #-1 == full left, 1 == full right
#learning parameters
Gamma = 0.99 #how much the reward will impact
Learning_Rate = 0.001 #the speed the AI will learn[
Batch_Size = 64 #amount of cars that will be traing per epoch
Memory_Size = 50_000 #how many runs it will remember
Target_Update_Steps = 1000

Exploration_Start = 1.0
Exploration_End = 0.05
Exploration_Decay = 0.0004

Stall_Limit = 1.5 #time that car can be almost still in seconds
Stall_Distance_EPS= 1.0 #px threshold for no movement

# Helper Functions
def draw_steering_wheel(steer):
    pygame.draw.circle(screen, Steer_Color, Steer_Center, Steer_Radius, 8)
    angle = -steer * 60 # degrees
    rad = math.radians(angle)

    x = Steer_Center[0] + math.cos(rad) * Steer_Radius
    y = Steer_Center[1] + math.sin(rad) * Steer_Radius

    pygame.draw.line(screen, Steer_Color, Steer_Center, (x, y), 3)

def draw_pedal(pos, value, color, label):
    x, y = pos
    pygame.draw.rect(screen, Pedal_BackGround, (x, y, Pedal_W, Pedal_H), border_radius=4)

    fill_h = int(Pedal_H * value)
    pygame.draw.rect(screen, color, (x, y + Pedal_H - fill_h, Pedal_W, fill_h), border_radius=4)

    txt = Font.render(label, True, (220, 220, 220))
    screen.blit(txt, (x - 4, y + Pedal_H + 5))

def Point_To_Segment_Distance(point_x, point_y, ax, ay, bx, by):
    vector_x, vector_y = point_x - ax, point_y - ay
    ux, uy = bx - ax, by - ay
    segment_len = ux * ux + uy * uy
    if segment_len == 0:
        return math.hypot(vector_x, vector_y)

    #Projection
    t = max(0.0, min(1.0, (vector_x * ux + vector_y * uy) / segment_len))
    proj_x = ax + t * ux
    proj_y = ay + t * uy
    return math.hypot(point_x - proj_x, point_y - proj_y)

def Ray_Cast(origin, angle):
    origin_x, origin_y = origin
    dx, dy = math.cos(angle), math.sin(angle)
    for dist in range(0, Max_Sensor_Distance, Sensor_Step):
        px = origin_x + dx * dist
        py = origin_y + dy * dist
        if px < 0 or px > Game_Width or py < 0 or py > Game_Height:
            return dist
        for i in range(0, len(obstacles)-1, 2):
            if Point_To_Segment_Distance(px, py, obstacles[i][0], obstacles[i][1], obstacles[i + 1][0], obstacles[i + 1][1]) < 2:
                return dist
    return Max_Sensor_Distance  #Sensor Rays did not hit anything

def get_state(car):
    sensors = [Ray_Cast((car.x, car.y), car.angle + a) / Max_Sensor_Distance for a in Sensor_Angles]
    #this is to maintain the values between 0 and 1, because neural network learns better when the values are in a constant range
    normalize_speed = car.speed/Max_Speed
    return np.array(sensors, [normalize_speed], dtype=np.float32)

class Car:
    def __init__(self):
        self.reset()

    def reset(self):
        self.x = Car_Width
        self.y = Car_Height
        self.angle = 0.0  #direction car is facing
        self.speed = 0.0
        self.angular_velocity = 0.0

    def step(self, dt, throttle, brake, steer):  #update the car phisics every frame
        acceleration = throttle * Max_Acceleration
        deceleration = brake *  Max_Acceleration * Brake_Force
        self.speed += (acceleration - deceleration) * dt           #dt == delta time

        if throttle < 0.1:
            self.speed -= Friction * dt

        self.speed = max(0.0, min(Max_Speed, self.speed))

        target_angular_velocity = steer * Max_Steer_Rate
        self.angular_velocity += (target_angular_velocity - self.angular_velocity) * min(1.0, Steer_Smoothing * dt)
        self.angle += self.angular_velocity * dt

        self.x += math.cos(self.angle) * self.speed * dt   # cosine controls the movement on the x axis
        self.y += math.sin(self.angle) * self.speed * dt   # sine controls the movement on the y axis
        return self.collision()

    def collision(self):
        hw, hh = Car_Width / 2, Car_Height / 2
        if self.x < hw or self.x > Game_Width - hw or self.y < hh or self.y > Game_Height - hh:
            return True

        for i in range(0, len(obstacles) - 1, 2):
            if Point_To_Segment_Distance(self.x, self.y, obstacles[i][0], obstacles[i][1], obstacles[i + 1][0], obstacles[i + 1][1]) < max(hw, hh):
                return True
        return False
    
    def draw_car(self, screen):
        car_surface = pygame.Surface((Car_Width, Car_Height), pygame.SRCALPHA)
        pygame.draw.rect(car_surface, Car_Color, (0, 0, Car_Width, Car_Height), border_radius=5)
        rotate = pygame.transform.rotate(car_surface, -math.degrees(self.angle)) #pygame uses degrees to turn, and positive angle rotate counter clockwise
        screen.blit(rotate, rotate.get_rect(center=(self.x, self.y)))

# Build the AI Brain
def build_brain():
    model = models.Sequential([layers.Input(shape=(Input_Dimensions, )), 
                               layers.Dense(units=128, activation='relu'), 
                               layers.Dense(units=128, activation='relu'), 
                               layers.Dense(Action_Dimensions)]) 
    #relu = retified learning unit          .Dense == hidden layers

    model.compile(optimizer=optimizers.Adam(Learning_Rate), loss="mse")
    return model

memory = deque(maxlen=Memory_Size) #when memory is full it automatically deletes the older ones
def training(online, target):
    if len(memory) < Batch_Size:
        return

    batch = random.sample(memory, Batch_Size)
    states, actions, rewards, next_states, dones = map(np.array, zip(*batch))

    q_values = online.predict(states, verbose=0)
    q_next_online = online.predict(next_states, verbose=0)
    q_next_target = online.predict(next_states, verbose=0)

    for i in range(Batch_Size):
        if dones[i]:
            q_values[i, actions[i]] = rewards[i]
        else:
            a_star = np.argmax(q_next_online[i]) #selects the best action
            q_values[i, actions[i]] = rewards[i] + Gamma * q_next_target[i, a_star]

    online.fit(states, q_values, verbose=0)


obstacles = []

def reward(collided, speed, front, brake_hold, distance):
    reward = 0

    if brake_hold < 0.3:    #make AI go forward
        reward += 0.02 * distance

    if speed < 30:
        reward -= 0.05

    if front < 0.6:
        reward -= (0.6 - front) * 2

    if front < 0.2 and speed > 120:
        reward -= 3

    if collided:
        reward -= 15

    return reward

def main():
    clock = pygame.time.Clock()
    car = Car()
    running = True
    episode_score = 0
    max_score = 0
    prev_mouse = None
    show_sensors = True
    state = get_state(car)
    brake_hold = 0.0
    stall_time = 0.0
    last_20_scores = deque(maxlen=20)

    epsilon = Exploration_Start
    steps = 0
    episode = 1

    online_network = build_brain()
    target_network = build_brain()
    target_network.set_weights(online_network.get_weights())

    while running:
        dt = clock.tick(60)/1000.0   #delta time == how much time has passed between 2 frames, returns the time in miliseconds
        screen.fill(Game_Back_Ground)
        pygame.draw.rect(screen, Panel_Back_Ground, rect=(0, Game_Height, W, Panel_Height))

        # Events
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_v:
                    show_sensors = not show_sensors
                elif e.key == pygame.K_c:
                    obstacles.clear()


        #Draw Obstacles
        if pygame.mouse.get_pressed()[0]:
            mouse_x, mouse_y = pygame.mouse.get_pos()
            if Game_Height > mouse_y:
                if prev_mouse:
                    obstacles.extend([prev_mouse, (mouse_x, mouse_y)])
                prev_mouse = mouse_x, mouse_y
        else:
            prev_mouse = None

        #AI Logic
        if random.random() < epsilon:
            action = random.randint(0, Action_Dimensions - 1)
        else:
            action = np.argmax(online_network.predict(state.reshape(1, -1), verbose=0))

            steer = Steer_Map[action]
            steer *= (0.3, 1.0 - car.speed / Max_Speed)

            front = state[2]
            brake = np.clip((0.6 - front) * 2.5, 0, 1)

            if brake > 0.05:
                throttle = 0.0
                brake_hold += dt
            else:
                throttle = max(0.3, 1 - abs(steer))
                brake_hold = 0.0

            prev_x, prev_y = car.x, car.y
            done = car.step(dt, throttle, brake, steer)
            dist = math.hypot(car.x - prev_x, car.y - prev_y)

            #stall detection
            if dist < Stall_Distance_EPS:
                stall_time += dt
            else:
                stall_time = 0.0

            reward = reward(done, car.speed, front, brake_hold, dist)
            next_state = get_state(car)

            if stall_time > Stall_Limit:
                done = True
                reward = -6.0

            memory.append((state, action, reward, next_state, done))
            training(online_network, target_network)

            state = next_state
            episode_score += 1
            steps += 1

            epsilon = max(Exploration_End, epsilon - Exploration_Decay)

            #update the target network
            if steps % Target_Update_Steps == 0:
                target_network.set_weights(online_network.get_weights())

            if done:
                last_20_scores.append(episode_score)
                max_score = max(max_score, episode_score)
                average20 = sum(last_20_scores) / len(last_20_scores)

                print(f"""Episode: {episode} | 
                      Score: {episode_score} |
                      Max: {max_score} |
                      Averege 20: {average20:.1f}""")

                episode += 1
                episode_score = 0
                brake_hold = 0
                car.reset()
                state = get_state(car)

        #Draw Obstacles
        for i in range(0, len(obstacles)-1, 2):
            pygame.draw.line(screen, Obstacle_Color, obstacles[i], obstacles[i+1], 3)

        #Draw the Sensors
        if show_sensors:
            for a in Sensor_Angles:
                d = Ray_Cast((car.x, car.y), car.angle + a)
                end_x = car.x + math.cos(car.angle + a) * d
                end_y = car.y + math.sin(car.angle + a) * d
                pygame.draw.line(screen, Sensor_Color, (int(car.x), int(car.y)), (int(end_x), int(end_y)), 1)
                pygame.draw.circle(screen, Sensor_Color, (int(end_x), int(end_y)), 3)

        car.draw_car(screen)

        #Panel UI
        average20_disponible = sum(last_20_scores) / len(last_20_scores) if last_20_scores else 0.0
        screen.blit(Font.render(f"Episode: {episode}, Score: {episode_score}, Max: {max_score}, Average: {average20_disponible:.1f}", 
                                True, (255, 255, 255)), (10, Game_Height + 8))

        screen.blit(Font.render(f"Episolon: {epsilon:.3f}"), True, (200, 200, 200), (10, Game_Height + 36))

        draw_steering_wheel(steer)
        draw_pedal(Throttle_Position, throttle, Throttle_Color, "T")
        draw_pedal(Brake_Position, brake, Brake_Color, "B")
        pygame.display.flip()

    pygame.quit()

if __name__ == '__main__':
    main()
