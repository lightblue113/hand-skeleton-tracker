"""Official RTMPose Hand5 ONNX inference for difficult hand frames."""

import hashlib
import zipfile
import cv2
import numpy as np
import onnxruntime as ort
from .refinement import partial_hand_box, skin_distance, candidate_score


class RTMPoseHand:
    def __init__(self, archive_path, threads=2):
        options=ort.SessionOptions()
        options.intra_op_num_threads=threads;options.inter_op_num_threads=1
        with zipfile.ZipFile(archive_path) as archive:
            name=next(name for name in archive.namelist() if name.endswith('/end2end.onnx'))
            model=archive.read(name)
        self.model_sha256=hashlib.sha256(model).hexdigest()
        self.session=ort.InferenceSession(model,sess_options=options,providers=['CPUExecutionProvider'])
        assert self.session.get_inputs()[0].shape[1:]==[3,256,256]

    def candidates(self,bgr,side,seed,*,roi_box=None,orientation_sign=None):
        height,width=bgr.shape[:2]
        box=partial_hand_box(bgr,side) if roi_box is None else roi_box
        if box is None:
            low,high=np.quantile(seed,[.05,.95],axis=0)
            box=(low[0]-20,high[0]+20,low[1]-15,height+70)
        boxes=[box,(box[0],box[1],box[2],height)]
        low,high=np.quantile(seed,[.05,.95],axis=0)
        boxes.append((low[0],high[0],low[1],high[1]))
        images=[];specs=[]
        for source_box in boxes:
            for scale in (1.15,1.45):
                x0,x1,y0,y1=source_box
                if max(x1-x0,y1-y0)<2:
                    continue
                center=np.array([(x0+x1)/2,(y0+y1)/2])
                extent=max(x1-x0,y1-y0)*scale
                transform=np.array([[256/extent,0,128-center[0]*256/extent],
                                    [0,256/extent,128-center[1]*256/extent]],np.float32)
                crop=cv2.warpAffine(bgr,transform,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                for mirror in (False,True):
                    image=crop[:,::-1] if mirror else crop
                    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB).astype(np.float32)
                    image=(image-np.array([123.675,116.28,103.53],np.float32))/np.array([58.395,57.12,57.375],np.float32)
                    images.append(np.ascontiguousarray(image.transpose(2,0,1)))
                    specs.append((center,extent,mirror,source_box,scale))
        outputs=self.session.run(None,{'input':np.stack(images)})
        simcc_x,simcc_y=outputs
        x=simcc_x.argmax(axis=2)/2
        y=simcc_y.argmax(axis=2)/2
        scores=np.minimum(simcc_x.max(axis=2),simcc_y.max(axis=2))
        distance=skin_distance(bgr)
        results=[]
        scoring_seed=np.full((21,2),[(box[0]+box[1])/2,(box[2]+min(box[3],height))/2])
        for index,(center,extent,mirror,source_box,scale) in enumerate(specs):
            local=np.column_stack((x[index],y[index]))
            if mirror:
                local[:,0]=255-local[:,0]
            xy=(local-128)*extent/256+center
            visible=((xy>=[0,0])&(xy<[width,height])).all(axis=1)
            confidence=float(scores[index,visible].mean()) if visible.any() else 0
            candidate=dict(xy=xy,presence=float(np.clip(confidence/.65,0,1)),joint_scores=scores[index].tolist(),
                model='RTMPose Hand5',mean_joint_score=confidence,roi_source='RTMPose_independent_crop',
                confidence_normalization_scale=.65,extent=float(extent),scale=scale,mirror=mirror)
            candidate_score(candidate,distance,scoring_seed)
            # Penalize mirrored finger identities using the observed palm
            # orientation; retain the model's original joint labels.
            sign=(1 if side=='Left' else -1) if orientation_sign is None else orientation_sign
            palm_order=float(sign*(xy[5,0]-xy[17,0]))
            candidate['palm_orientation_penalty']=max(0,15-palm_order)*.6
            candidate['score']+=candidate['palm_orientation_penalty']
            results.append(candidate)
        results.sort(key=lambda item:item['score'])
        return results
