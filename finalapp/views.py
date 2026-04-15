from django.shortcuts import render

# Create your views here.
from django.shortcuts import render

import numpy as np
#from .views import detail_view
from django.urls import path

from django.shortcuts import (get_object_or_404,
                              render,
                              HttpResponseRedirect)
import os
import pandas as pd
import pickle

# def homepage1(request):
#     return render(request,"homepage1.html")

# def tpage(request):
#     return render(request,"t.html")



#model code form
def index(request):
    return render(request,'index.html')

# Model will be loaded inside the predict function to avoid startup issues
def predict(request):
    if request.method=='POST':       
        try:
            # Load model inside the function to avoid startup issues
            my_dir = os.path.dirname(__file__)
            pickle_file_path = os.path.join(my_dir, 'lr_clf.pkl')
            with open(pickle_file_path, 'rb') as pickle_file:
                model = pickle.load(pickle_file)
            
            temp={}
            p={} #personality dict
            d={"Strongly Disagree": 1,"Disagree":2,"Slightly Disagree":3,"Neutral":4,"Slightly Agree":5,"Agree":6,"Strongly Agree":7}
            # Map numeric ratings to categorical values as expected by the original model
            rating_map = {1: "Not Interested", 2: "Poor", 3: "Beginner", 4: "Average", 5: "Intermediate", 6: "Excellent", 7: "Professional"}
            
            temp['Database Fundamentals'] = rating_map[int(request.POST.get('db_rating'))]
            temp['Computer Architecture'] = rating_map[int(request.POST.get('comp_arch_rating'))]
            temp['Distributed Computing Systems'] = rating_map[int(request.POST.get('dist_comp_rating'))]
            temp['Cyber Security'] = rating_map[int(request.POST.get('cybersecurity'))]
            temp['Networking'] = rating_map[int(request.POST.get('networking'))]
            temp['Software Development'] = rating_map[int(request.POST.get('development'))]
            temp['Programming Skills'] = rating_map[int(request.POST.get('programmingskills'))]
            temp['Project Management'] = rating_map[int(request.POST.get('project_management_rating'))]
            temp['Computer Forensics Fundamentals'] = rating_map[int(request.POST.get('computer_forensics_fundamental_rating'))]
            temp['Technical Communication'] = rating_map[int(request.POST.get('technical_communication_rating'))]
            temp['AI ML'] = rating_map[int(request.POST.get('ai_ml_rating'))]
            temp['Software Engineering'] = rating_map[int(request.POST.get('software_eng_rating'))]
            temp['Business Analysis'] = rating_map[int(request.POST.get('business_analysis_rating'))]
            temp['Communication skills'] = rating_map[int(request.POST.get('communication_skills_rating'))]
            temp['Data Science'] = rating_map[int(request.POST.get('data_science_rating'))]
            temp['Troubleshooting skills'] = rating_map[int(request.POST.get('troubleshooting-rating'))]
            temp['Graphics Designing'] = rating_map[int(request.POST.get('graphics-designing-rating'))] 

            # Add personality features that the model expects
            # Calculate personality scores from the form data
            p['ext1']=int(d[request.POST.get('ext1')])
            p['ext2']=int(d[request.POST.get('ext2')])
            p['ext3']=int(d[request.POST.get('ext3')])
            p['ext4']=int(d[request.POST.get('ext4')])
            p['est1']=int(d[request.POST.get('est1')])
            p['est2']=int(d[request.POST.get('est2')])
            p['est3']=int(d[request.POST.get('est3')])
            p['est4']=int(d[request.POST.get('est4')])

            p['agr1']=int(d[request.POST.get('agr1')])
            p['agr2']=int(d[request.POST.get('agr2')])
            p['agr3']=int(d[request.POST.get('agr3')])
            p['agr4']=int(d[request.POST.get('agr4')])
            p['csn1']=int(d[request.POST.get('csn1')])
            p['csn2']=int(d[request.POST.get('csn2')])
            p['csn3']=int(d[request.POST.get('csn3')])
            p['csn4']=int(d[request.POST.get('csn4')])
            p['opn1']=int(d[request.POST.get('opn1')])
            p['opn2']=int(d[request.POST.get('opn2')])
            p['opn3']=int(d[request.POST.get('opn3')])
            p['opn4']=int(d[request.POST.get('opn4')])
            p['otc']=int(d[request.POST.get('otc')])
            p['hed']=int(d[request.POST.get('hed')])

            p['ste1']=int(d[request.POST.get('ste1')])
            p['ste2']=int(d[request.POST.get('ste2')])
            p['ste3']=int(d[request.POST.get('ste3')])
            p['ste4']=int(d[request.POST.get('ste4')])

            p['con']=int(d[request.POST.get('con')])
            p['emo']=int(d[request.POST.get('emo')])

            p['set1']=int(d[request.POST.get('set1')])
            p['set2']=int(d[request.POST.get('set2')])
            p['set3']=int(d[request.POST.get('set3')])
            p['set4']=int(d[request.POST.get('set4')])
            
            # Calculate personality scores
            temp['otc']=p['otc']/7
            temp['hed']= p['hed']/7
            temp['ste']= (p['ste1'] + p['ste2'] + p['ste3'] + p['ste4'])/28
            temp['set']= (p['set1'] + p['set2'] + p['set3'] + p['set4'])/28
            temp['con']= p['con']/7
            temp['emo']=p['emo']/7
            temp['ext'] = (p['ext1'] + p['ext2'] + p['ext3'] + p['ext4'])/28
            temp['agr'] = (p['agr1'] + p['agr2'] + p['agr3'] + p['agr4'])/28
            temp['csn'] = (p['csn1'] + p['csn2'] + p['csn3'] + p['csn4'])/28
            temp['opn'] = (p['opn1'] + p['opn2'] + p['opn3'] + p['opn4'])/28
            
            # Add the personality features with the exact expected names
            temp['Agreeableness'] = temp['agr']
            temp['Conscientousness'] = temp['csn']
            temp['Conversation'] = temp['con']
            temp['Emotional_Range'] = temp['emo']
            temp['Extraversion'] = temp['ext']
            temp['Openness'] = temp['opn']
            temp['Openness to Change'] = temp['otc']  # Changed from OTC
            temp['Hedonism'] = temp['hed']  # Changed from HED
            temp['Self-enhancement'] = temp['ste']  # Changed from Stability
            temp['Self-transcendence'] = temp['set']  # Changed from Set
            
            # Create DataFrame with features in the exact order the model expects
            from sklearn import preprocessing
            label_encoder = preprocessing.LabelEncoder()
            
            # Define features in the exact order the model expects
            feature_order = [
                'Database Fundamentals', 'Computer Architecture', 'Distributed Computing Systems', 
                'Cyber Security', 'Networking', 'Software Development', 'Programming Skills', 
                'Project Management', 'Computer Forensics Fundamentals', 'Technical Communication', 
                'AI ML', 'Software Engineering', 'Business Analysis', 'Communication skills', 
                'Data Science', 'Troubleshooting skills', 'Graphics Designing', 'Openness',
                'Conscientousness', 'Extraversion', 'Agreeableness', 'Emotional_Range', 
                'Conversation', 'Openness to Change', 'Hedonism', 'Self-enhancement', 'Self-transcendence'
            ]
            
            # Create ordered data dictionary
            ordered_data = {}
            for feature in feature_order:
                if feature in temp:
                    ordered_data[feature] = temp[feature]
                else:
                    ordered_data[feature] = 0.5  # Default value for missing features
            
            # Create DataFrame with correct order
            testdata = pd.DataFrame([ordered_data])
            
            # Apply label encoding only to technical skill columns (first 17)
            tech_columns = feature_order[:17]
            for column in tech_columns:
                testdata[column] = label_encoder.fit_transform(testdata[column])
            
            scoreval=model.predict(testdata)[0]
            pred=''
            if scoreval == 0:
                   pred = 'AI ML Specialist'
            elif scoreval==1:
                pred = 'API Specialist'
            elif scoreval ==2:
                pred = 'Application Support Engineer'
            elif scoreval ==3:
                pred = 'Business Analyst'
            elif scoreval ==4:
                pred = 'Customer Service Executive'
            elif scoreval ==5:
                pred = 'Cyber Security Specialist'
            elif scoreval ==6:
                pred = 'Database Administrator'
            elif scoreval ==7:
                pred = 'Graphics Designer'
            elif scoreval ==8:
                pred = 'Hardware Engineer'
            elif scoreval ==9:
                pred = 'Helpdesk Engineer'
            elif scoreval ==10:
                pred = 'Information Security Specialist'
            elif scoreval ==11:
                pred = 'Networking Engineer'
            elif scoreval ==12:
                pred = 'Project Manager'
            elif scoreval ==13:
                pred = 'Software Developer'
            elif scoreval ==14:
                pred = 'Software tester'
            elif scoreval ==15:
                pred ='Technical Writer'
            
            #for top 3
            probs_1= model.predict_proba(testdata)
            
            probs=probs_1[0]
            m=len(probs)
            roles={probs[0]:'AI ML Specialist',probs[1]:'API Specialist', probs[2]:'Application Support Engineer',
            probs[3]:'Business Analyst'
            ,probs[4]:'Customer Service Executive',probs[5]:'Cyber Security Specialist',
            probs[6]:'Database Administrator'
            ,probs[7]:'Graphics Designer'
            ,probs[8]:'Hardware Engineer',probs[9]:'Helpdesk Engineer',probs[10]:'Information Security Specialist',
            probs[11]:'Networking Engineer'
            ,probs[12]:'Project Manager',probs[13]:'Software Developer',probs[14]:'Software tester',probs[15]:'Technical Writer'}

            x=np.sort(probs)
            top=x[13:16]  # Get top 3 from 16 roles (0-15)
            l=[]

            for i in range(2,-1,-1):
                l.append([roles[top[i]],int(top[i]*100)])
            
            # pages={'AI ML Specialist':'https://resources.workable.com/machine-learning-engineer-job-description#:~:text=Designing%20and%20developing%20machine%20learning,Implementing%20appropriate%20ML%20algorithms'}
            # yy=pages[l[0][0]]
            return render(request,'result.html',{'result':pred,'x':l[0][0],'y':l[1][0],'z':l[2][0]})
            #return render(request,'result.html',{'result':pred,'x':l[0][0],'y':l[1][0],'z':l[2][0],'po':yy})
        except Exception as e:
            import traceback
            print(f"Error in predict function: {e}")
            print(f"Traceback: {traceback.format_exc()}")
            return render(request,'result.html',{'result':f'Error: {str(e)}','x':'Please try again','y':'','z':''})
    else:
        # Handle GET request - redirect to index
        return render(request,'index.html')
