import torch
import torch.nn as nn
import numpy as np
import cv2
from collections import deque
import pygame
import random
import time
class envirmment():
    def __init__(self):
        pygame.init()
        self.width=640
        self.height=480
        self.screen = pygame.display.set_mode((640, 480))
        self.clock = pygame.time.Clock()
    def get_object(self):
        self.clock.tick(30)
        return self.cx/self.width,self.cy/self.height,self.crosshair_x/self.width,self.crosshair_y/self.height
    def reset (self):
        self.fill=self.screen.fill((0,0,0))
        self.crosshair_x=np.random.randint(0,self.width)
        self.crosshair_y=np.random.randint(0,self.height)
        self.cx=np.random.randint(0,self.width)
        self.cy=np.random.randint(0,self.height)
        self.cross=pygame.draw.circle(self.screen, (0, 255, 0), (self.crosshair_x, self.crosshair_y), 10)
        self.target=pygame.draw.rect(self.screen,(255,0,0),(self.cx,self.cy,50,50))
        self.prev_distance=np.sqrt((self.cx/self.width-self.crosshair_x/self.width)**2 + (self.cy/self.height-self.crosshair_y/self.height)**2)
        pygame.display.flip()
        return self.get_object()
    def step(self,action):
        cx,cy,_,_=self.get_object()
        if action==0:
            self.crosshair_y=min(self.height,self.crosshair_y+10)
        if action ==1:
            self.crosshair_y=max(0,self.crosshair_y-10)
        if action==2:
            self.crosshair_x=min(self.width,self.crosshair_x+10)
        if action==3:
            self.crosshair_x=max(0,self.crosshair_x-10)
        distance=np.sqrt((cx-self.crosshair_x/self.width)**2 + (cy-self.crosshair_y/self.height)**2)
        if distance <0.05:
            done=True
            reword=10
        else:
            reword=self.prev_distance-distance
            done=False
        self.prev_distance=distance
        self.screen.fill((0,0,0))
        pygame.draw.rect(self.screen, (255,0,0), (self.cx, self.cy, 50, 50))
        pygame.draw.circle(self.screen, (0,255,0), (self.crosshair_x, self.crosshair_y), 10)
        pygame.display.flip()
        return [cx-self.crosshair_x/self.width, cy-self.crosshair_y/self.height, self.crosshair_x/self.width, self.crosshair_y/self.height], done, reword

class actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(4,36)
        self.hidden=nn.Linear(36,144)
        self.hidden2=nn.Linear(144,36)
        self.output=nn.Linear(36,4)
    def forward(self,x):
        x=nn.functional.relu(self.input(x))
        x=nn.functional.relu(self.hidden(x))
        x=nn.functional.relu(self.hidden2(x))
        x=torch.softmax(self.output(x) , dim=-1)
        return x
class critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(4,36)
        self.hidden=nn.Linear(36,144)
        self.hidden2=nn.Linear(144,36)
        self.output=nn.Linear(36,1)
    def forward(self,x):
        x=nn.functional.relu(self.input(x))
        x=nn.functional.relu(self.hidden(x))
        x=nn.functional.relu(self.hidden2(x))
        x=self.output(x)
        return x
gamma=0.9
act=actor()
crit=critic()
loss=nn.MSELoss()
optimize1=torch.optim.Adam(crit.parameters(),lr=0.001)
optimize2=torch.optim.Adam(act.parameters(),lr=0.001)
losss = None
env=envirmment()
train=True
if train==True:
    for episode in range(10000):
        done=False 
        steps=0
        current_state = env.reset()
        log_probs=[]
        rewords=[]
        current_states=[]
        next_states=[]
        actions=[]
        dones=[]
        G=0
        returnes=[]
        while not done and steps<500:
            steps+=1
            probs=act(torch.FloatTensor(current_state))
            dist=torch.distributions.Categorical(probs)
            action=dist.sample().item()
            log_prob=dist.log_prob(torch.tensor(action))
            next_state,done,reword=env.step(action)
            rewords.append(reword)
            actions.append(action)
            current_states.append(current_state)
            next_states.append(next_state)
            log_probs.append(log_prob)
            dones.append(done)
            current_state=next_state
            k=0
        while k <len(rewords):
            i=0
            G=0
            for rewo in rewords[k:len(rewords)]:
                G=rewo*(gamma**i)+G
                i+=1
            returnes.append(G)
            k+=1
        returnesB=torch.FloatTensor(returnes)
        print(returnes[0])
        dones_B=torch.FloatTensor(dones)
        log_probsB=torch.stack(log_probs)
        rewordsB=torch.FloatTensor(rewords)
        current_stateB=torch.FloatTensor(current_states)
        next_statesB=torch.FloatTensor(next_states)
        actionsB=torch.LongTensor(actions)
        with torch.no_grad():
            adv=returnesB
        losss=loss(crit(current_stateB).view(-1),adv)
        losss2=-(log_probsB*(adv.view(-1)-crit(current_stateB).view(-1).detach())).mean()
        optimize1.zero_grad()
        losss.backward()
        optimize1.step()
        optimize2.zero_grad()
        losss2.backward()
        optimize2.step()
        print(f" episonde : {episode} || steps : {steps} " )
        torch.save(crit.state_dict(),'critic.pth')
        torch.save(act.state_dict(),'actor.pth')
        print(f"brain saved succ")

if train==False:
    print(f"kola")