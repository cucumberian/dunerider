// Small neural-network behaviour model of the motocross bike.
//
// A compact MLP (28 features -> 48 tanh -> 10 outputs) trained offline on
// ~38k transitions recorded from the REAL Bike physics. It predicts where the
// bike will be ~0.25 s later from its current state:
//   inputs : speed, radial velocity, clearance over the sand, wheel contacts,
//            pitch/roll rates, slopes, sink, controls, and the terrain
//            profile 8/20/40 m ahead + sideways.
//   outputs: speed, radial velocity, clearance, pitch, pitchRate, yawRate,
//            airborne flag, crashed flag, side-slip velocity, future ground
//            slope along the heading.
// The real physics stays authoritative; this is a behaviour/forecast model
// (and can drive the bike through a tiny model-predictive controller).
class BikeNN {
    static H = 0.25;              // prediction horizon, seconds
    static NIN = 28;
    static NHID = 48;
    static NOUT = 10;
    static OUT_SCALE = [50, 10, 8, 1.5, 5, 2, 1, 1, 15, 1];

    // weights are filled by tools/train_bikenn.py (JSON embedded below)
    static WEIGHTS = {
        inScale: [4.19064,2.23628,4.16041,10.74904,2.51255,1.06035,1.07176,1.40823,2.43796,9.58115,0.93518,3.70559,3.08913,3.90797,2.21621,3.8894,3.14783,1.85508,3.17993,9.24446,5.5517,2.07228,2.71865,2.00677,2.20371,1.5528,0.67463,3.78836],
        inBias: [-1.31987,-0.0573,-1.24507,0.14319,-0.47503,0.35562,0.38834,-0.03525,0.01786,-0.00739,-0.01639,-0.17164,0.02132,-0.68058,-1.53408,-0.35188,0.00554,-0.00241,-0.35128,-8.79195,-0.18425,-0.75735,-0.01953,-0.00521,0.02339,0.00725,0.08504,-0.28313],
        W1: [0.0522,-0.099,0.1451,0.2627,0.1669,-0.088,-0.3272,3.3867,2.3879,0.0165,0.1355,-0.0354,-0.0149,-0.4253,0.135,0.0015,0.1104,0.2415,0.0841,0.2117,-0.8938,0.0039,-1.0138,0.2647,0.0872,0.0047,-0.0377,0.0251,0.6031,-0.649,-0.3334,0.268,-1.553,1.6062,0.2649,-0.0078,0.2049,0.293,0.0314,-0.4156,-0.0381,-1.6319,0.0046,0.0033,0.0758,-0.0714,0.1518,-0.0266,-0.4737,-0.1746,1.8772,-0.1811,0.1656,0.5686,-0.1272,0.1483,-0.1518,0.0893,-1.0764,0.461,-1.4066,0.1067,0.8477,-0.0329,1.6303,0.2558,-0.3995,0.0008,-0.3874,1.2693,-0.3039,-0.0018,0.0046,0.3279,-0.1286,-0.6376,0.1753,0.5495,-0.7401,-0.1284,-0.1155,0.2715,-0.0871,-0.2843,0.085,-0.3146,-0.1844,0.0281,-0.261,-0.0521,0.0297,-0.0164,-0.0783,-0.0235,-0.0131,-0.0149,0.0019,-0.0336,-0.0106,0.0277,0.0464,-0.0338,-0.0322,-0.0244,0.0016,-0.0235,0.0795,0.0058,-0.0003,0.0256,-0.0031,-0.0257,-0.6724,-0.4647,-1.0512,-0.1564,-1.175,0.5582,0.2156,-0.2931,-0.0729,0.1433,0.0674,0.0252,0.1576,0.3289,-0.0518,-0.6848,-0.068,-0.153,-0.0622,-0.2287,0.578,0.6021,0.3536,-0.0069,0.4983,-0.6464,-0.7796,0.0831,-0.172,0.2102,0.1212,-0.5103,2.6569,0.9436,0.9958,0.5535,-0.3579,-0.2188,-0.3474,0.2806,-0.1206,0.9504,0.2169,0.1601,0.0094,-0.3075,-0.2502,0.207,-0.7817,0.5599,-0.3326,-0.3436,0.6198,-0.1298,0.8416,-1.7298,-0.491,0.2468,0.9491,-0.0676,1.1377,-0.1513,0.5053,-0.4515,0.0842,-1.0322,0.2611,-0.679,-0.0025,-0.6162,-0.5046,-0.4882,-0.0037,0.0411,0.1977,-0.1559,-0.3506,0.048,0.4589,-0.1323,0.0993,-0.3931,-0.0995,-0.1486,0.2541,0.0524,-0.2814,0.066,0.8563,1.3089,1.3783,0.1773,-0.1262,0.0302,-0.0049,0.0265,-0.018,0.4082,0.0547,0.0024,0.0213,-0.0271,0.0215,-0.0041,-0.0024,0.9285,-0.0923,0.0794,-0.0404,0.0192,5.4222,-0.8804,0.3924,-0.0842,0.4325,0.0623,1.3167,-0.0022,-0.2247,1.2212,0.321,0.5508,-0.4595,0.1557,-0.3388,0.3999,0.6333,0.2666,0.0151,0.0206,0.1568,-0.0518,0.4631,0.5713,0.1034,-0.026,0.2608,-0.8949,-0.8418,0.3207,-0.4669,0.1196,0.2695,0.4148,2.2675,-0.7819,-0.2443,-3.4217,-1.7331,0.1588,-0.1015,0.159,-0.1037,-1.2363,0.0786,0.089,0.0463,-0.1843,-0.0078,-0.1483,0.1842,-0.1714,0.4741,0.255,-0.0535,0.3398,0.061,0.0413,1.2764,-1.0555,0.363,0.322,-0.8248,-0.282,0.0217,0.3024,0.0448,-0.1175,-0.4733,0.291,-0.2152,-0.6081,0.281,0.3361,0.0394,0.0679,0.08,0.4,-0.5681,-0.2069,-0.8412,0.1448,-0.3343,-0.3352,0.1528,0.018,0.518,-1.0797,-0.1315,-0.3988,-3.521,-0.1023,-0.0166,-0.0178,-0.3939,0.2163,0.4041,0.4347,0.223,0.141,-0.3933,-0.2598,-0.1878,-0.1478,0.139,0.2201,1.0221,0.8904,0.2925,0.0956,0.0636,0.1904,-0.506,-0.2877,-0.3337,-0.515,0.6675,0.1793,3.4019,-0.282,-0.7393,0.1087,-0.1811,0.1343,0.1397,-0.1165,0.0016,0.1828,0.3232,0.2413,-0.3055,0.0212,0.8539,0.2522,0.0705,0.1113,-0.7814,-0.5642,0.5534,-0.0618,0.1929,0.1443,0.2403,0.0945,-0.3877,0.4709,1.1119,0.4797,0.4165,1.5871,0.741,-0.6132,0.0186,-0.11,0.0483,0.3389,-0.1853,-0.2694,0.2555,-0.3705,0.7047,0.25,-0.8474,-1.2326,0.0804,0.0997,-0.1456,-0.0092,-0.0495,0.7758,-0.021,-0.0556,0.021,0.0061,0.0025,0.017,-0.0107,0.2446,0.128,0.0056,0.0049,0.0027,0.0052,-0.0118,0.0155,0.0206,0.0292,0.0617,-0.0133,0.0038,-0.0036,-0.0624,-0.035,0.0086,0.0094,0.0014,0.0365,-0.0688,0.2089,-0.105,0.2932,0.0263,-0.8847,-0.3494,-0.0771,1.0795,0.7914,0.3071,0.0812,-0.2187,0.104,-0.0847,-0.0854,-0.1803,-0.1726,0.221,0.1657,0.3633,0.2471,0.5711,-1.4561,-0.1877,0.6164,-0.4655,0.0095,-0.0217,0.0667,-0.6468,-0.3537,-0.9121,-0.8914,-0.0314,0.352,-3.1815,-1.7789,0.2953,-0.1621,-0.2631,0.2078,-0.0295,0.2151,-0.065,0.0148,-0.049,-0.0368,-0.6966,-0.6227,0.3262,0.1642,0.411,0.1669,-0.4692,-0.1081,0.1507,0.5394,-0.25,0.0221,-0.2297,-0.5736,0.0162,-0.0662,-1.1606,-0.6331,0.2829,-0.0075,0.3937,0.1773,-0.1809,0.1411,0.2915,0.0076,-0.05,0.238,-0.1294,-0.6031,0.4186,-0.6063,-0.1536,0.072,0.305,-0.046,-0.2935,-0.212,-0.2722,0.9158,-0.1498,2.7605,-0.0076,0.4067,-2.346,-1.0668,-0.0166,-0.1824,-0.0319,-0.0522,-0.236,-0.1333,-0.3185,0.0369,0.3046,-0.035,0.212,-0.6436,0.0436,-1.3009,0.3256,0.1157,-0.1377,0.4681,-0.0755,0.0813,0.0806,0.462,-0.4155,2.4263,0.0465,-0.1635,-0.4406,0.0918,0.0918,0.0585,0.1363,-0.069,0.3057,0.028,-0.019,-0.2622,-0.0767,0.2013,0.1856,0.1174,0.1154,0.3819,-0.0202,-0.1755,0.3431,0.3101,-0.3821,-1.7385,0.702,-0.9987,-0.2755,1.9878,0.2115,0.1586,-0.2886,0.2456,0.2905,0.4305,0.1402,0.0446,0.5543,0.3235,0.1923,-0.1172,0.2071,-0.0113,-0.6892,-1.1908,0.0915,-0.9035,-0.1004,-0.3412,0.0957,-0.1614,0.5407,0.1341,0.7984,0.559,0.0068,-0.5744,-0.4015,0.0119,-0.0997,-0.0419,0.2168,0.1418,0.7025,-0.355,0.3135,-0.0192,0.5959,0.9787,-0.5546,-0.6088,-0.2054,0.8809,-0.4462,-0.6282,-0.2187,0.4292,0.6671,-0.1892,0.1283,-0.494,1.961,0.1657,-0.8969,0.5571,-0.0173,-0.3988,0.0786,0.3436,-0.2398,-0.1087,0.4878,0.3196,-0.2762,0.353,-0.0964,0.172,0.7088,-0.3019,-0.7877,0.4576,-0.1571,0.9254,-0.301,-0.3308,-0.0097,-0.6115,0.318,-0.4306,0.6855,0.1673,0.4143,0.7484,0.6159,0.4183,-0.2083,0.2257,0.3182,-0.3419,-0.0099,-0.412,0.1889,0.1197,0.6826,0.2166,-0.0577,-0.0295,-0.3523,-1.1624,1.4769,-1.244,0.2565,-0.1324,0.4758,-0.3536,-1.1997,0.4781,0.1783,-0.5518,-0.0765,-3.8281,0.5767,0.6758,0.6805,-0.3799,-0.0696,0.0644,-0.1611,0.072,0.0098,0.0431,0.0758,0.1433,-0.0525,0.1366,-0.3346,0.063,0.1101,0.2249,-0.2091,-0.0689,-0.0704,-1.3397,0.1026,-0.0582,1.9829,0.3359,0.1618,1.3359,-0.2846,0.1568,-0.0762,0.2255,0.289,-0.078,-0.1565,-0.2795,1.0021,-0.1144,-0.2238,0.1049,-0.1484,0.0162,0.2788,-0.6999,-0.3702,-0.0212,-0.433,0.3322,0.0657,-0.5114,0.1169,0.354,1.4967,-0.0699,0.7043,0.2239,-0.0353,0.543,1.2367,-0.1261,0.0924,-0.8805,0.1586,-0.5905,-0.3717,0.0536,0.1397,-0.1713,0.5946,-0.4494,-0.6401,-0.2645,0.7703,-0.0707,0.2602,-0.4182,0.0371,0.1379,0.1085,0.3523,0.3277,-0.4943,-0.1359,-0.562,-0.251,-0.0185,0.3383,-0.4119,0.0497,-0.0011,0.0453,0.1681,-0.1042,0.0538,0.0543,-0.1295,-0.0896,-0.0607,0.0635,-0.4176,-0.171,-0.3031,0.1592,0.1374,-0.1227,-0.1232,-0.5105,0.1279,-0.5268,-0.111,0.3983,-0.3794,-1.0311,0.2391,0.0774,-0.3283,-0.4042,0.1623,-0.1006,0.627,-0.5164,0.3432,0.0455,-0.1409,-0.0004,0.0161,0.0514,-1.5661,-0.2611,-2.0226,-1.0982,1.0501,0.1413,0.4691,-0.0359,0.0799,0.0852,1.0944,0.1907,0.7944,0.4368,-0.0129,0.1813,-0.3593,0.0835,0.1113,0.26,0.0906,0.3199,-0.2211,-0.3675,0.1521,-0.0111,0.1928,0.2253,0.014,-0.364,-1.5854,-0.0724,-0.063,-0.4826,0.249,-0.5374,-0.0926,-0.2959,0.9712,0.1208,1.7532,-1.0586,-0.844,0.5636,0.1866,-0.3631,-0.8216,-0.5489,0.3574,-0.8345,-0.6379,-0.4972,-0.0204,0.1866,-0.0833,-0.4914,-0.1497,0.2155,0.4843,-0.2182,0.3959,0.4299,0.4195,-0.739,-0.0247,0.3013,-0.3291,0.0641,2.7013,-0.5912,-1.2443,2.5282,0.4584,0.1114,-0.0875,-0.0558,-0.0401,0.2322,0.0392,0.1537,-0.1051,0.227,-0.085,0.6274,0.0357,0.0512,-0.9079,-0.5922,0.2922,-1.2587,0.0395,-0.9296,-0.1415,0.3723,0.1273,-0.8991,-1.5489,0.3299,0.8897,1.0035,0.288,0.9472,-0.2073,0.4019,0.1824,0.3752,0.908,0.0618,0.2806,-0.5377,-0.2919,-0.1324,-1.0753,-0.1746,0.1234,-0.0302,-0.5672,0.5424,-0.5877,0.3745,0.5702,0.1374,-0.4301,0.1343,-1.0537,0.3908,-0.448,-0.3546,-0.156,-0.141,0.548,0.0136,-0.232,0.0127,0.0279,-0.423,-0.2429,0.3169,0.255,-0.7255,-0.2772,0.3451,-0.086,-0.372,0.0559,-0.0859,-0.1528,-0.1977,0.1215,0.5096,0.4565,0.1501,0.6701,-0.5462,0.3156,0.2108,-0.4443,0.2359,-0.5952,-0.0655,0.1574,0.1958,0.036,-0.0394,0.2646,0.1208,-0.6333,0.2809,0.5251,-0.4176,1.9945,1.1952,-0.8898,0.3925,0.528,-0.9753,-0.3419,0.3476,0.2772,0.1429,0.8479,0.2508,0.3239,-0.6952,-0.1762,0.0408,0.0235,0.14,0.0358,1.3778,-0.1005,0.0746,0.0447,-0.099,0.2166,-0.1086,0.0359,-0.6535,-0.1221,0.0985,-0.31,-0.0743,1.3392,0.1054,-0.386,-0.9175,-0.6104,0.305,-4.0673,-1.2557,-0.4861,-0.1006,-0.0731,-0.3699,-0.2448,0.4534,-0.0854,-0.4474,-0.3846,0.1464,0.1322,-0.0513,0.1896,0.177,-0.1651,-0.6908,0.9903,0.2572,0.2322,-0.0156,-0.2614,-1.1062,-0.8795,-0.0473,-0.2002,-0.8257,1.6784,-0.6032,-0.2964,0.3427,-0.1392,0.4675,0.6505,-0.6104,0.1723,-0.0926,0.2199,-0.2136,0.5877,-0.3023,0.0246,0.363,-1.4785,-0.5513,0.114,-0.4455,0.2794,-1.1683,-0.1493,-0.5993,0.046,0.263,-0.4922,0.0307,-0.536,-0.3185,-0.1966,-0.3105,0.2746,-0.1149,-0.0061,-0.0306,0.0428,0.0174,-0.054,0.0249,0.2262,0.2586,0.1704,0.0624,-1.1987,0.1968,-0.0868,0.2902,-0.0356,-0.0409,0.1237,-0.6461,0.0368,0.8745,-0.2344,-0.4898,-1.3006,-0.7466,-0.4023,-0.3356,0.4548,-0.5093,-0.5587,-1.1444,0.7996,-0.5767,0.3633,-0.1083,0.1269,-0.1723,0.1149,0.7064,-0.2682,-0.0947,-0.5451,-0.0981,0.1361,-0.2645,0.4598,0.2328,0.0166,-0.3762,-0.0935,0.0755,-4.1933,1.084,0.8453,0.1146,0.3381,0.0397,-0.0504,0.0188,0.0375,0.6293,-0.0736,-0.1363,0.0688,0.2481,0.0869,0.3709,-0.0476,0.0231,-0.2013,-0.1712,0.155,0.1263,0.455,-1.5668,-0.0477,-0.2384,0.2803,0.0847,-2.6928,0.1987,0.3411,3.0041,1.8693,-0.0669,-0.5367,0.1964,-0.2341,-0.7614,0.4622,0.7054,0.105,-0.0527,-2.4292,-0.3839,-0.2719,0.2431,1.0492,0.3539,0.1552,0.2325,0.1461,0.2299,-0.469,0.1038,0.7135,-0.1371,3.4914,-0.7706,-0.5451,0.4048,0.0639,-0.1476,0.0779,-0.0698,-0.0431,-0.3631,0.0696,0.1067,-0.0163,-0.0541,-0.0142,-0.1111,0.1265,0.3239,0.173,0.3023,-0.1899,0.2434,0.058,-0.8279,-0.8155,0.3803,0.2501,0.0612,-0.0983,0.008,-0.0873,0.5949,0.4753,0.098,-0.2421,0.0523,0.238,-0.0645,-0.2349,-0.2701,-0.0344,0.0041,0.0046,-0.4369,0.6914,1.4202,0.338,-0.1581,-0.2673,-0.1318,0.2262,1.7641,0.0033,-0.3887,0.6906,0.0535,-3.5015,-0.198,0.4641,-4.0867,-1.1519,-0.0983,-0.1486,0.0266,0.415,-0.3874,-0.1911,0.0816,-0.0798,-0.3383,0.355,0.0165,-0.8041,-0.0297,-0.4343,0.1412,-0.1849,0.1812,-0.3355,0.0767,0.4928,-0.3841,1.2529,-0.2547,0.6864,0.0838,-0.3113,0.3459,0.4658,-0.2211,1.2987,0.549,0.4828,0.1421,-0.4978,-0.3268,0.1708,-0.0073,-0.0132,0.4073,-1.1911,0.7816,0.2351,0.5879,0.1176,-0.3143,-0.5416,-0.2987,0.0147,0.2818,0.312,0.0267,0.7422,-0.0115,-0.0416,0.4176,-0.6056,0.0906,-0.3833,0.0081,0.521,0.1555,-0.6876,0.5874,-0.1033,-0.2002,0.2917,-0.1663,-0.322,-0.0197,1.0158,0.7602,-0.7074,-0.2932,-1.3435,0.9565,0.5839,0.5793,0.3332,-0.3975,0.4671,-0.6528,0.6702,1.8363,0.5046,-0.3813,-0.3266,0.2754,0.2377,0.8468,-0.1381,-0.0187,-0.0676,-0.1644,-0.5284,0.1026,1.5275,0.1867,1.5637,-0.2071,-0.4822,0.1845,-0.3575,-0.1067],
        b1: [0.9367,-0.7786,-0.4175,1.0251,-1.3771,0.4509,0.2107,-1.0055,0.9426,0.5184,0.8187,-1.0623,-0.106,0.7808,0.1135,0.4541,1.0999,0.2531,-0.8726,1.0392,0.3573,-0.4952,-0.7505,-1.0356,-0.4955,0.8819,0.2913,1.0588,1.2833,-0.1037,0.5296,0.1435,0.5709,0.8577,-0.2448,0.9107,-0.3527,0.498,1.2625,-0.4362,-0.6282,0.5254,-0.3504,-1.0863,1.4485,1.2089,0.0334,-0.9126],
        W2: [0.0252,0.0021,0.0045,-0.1981,-0.0364,0.001,0.0386,-0.0056,0.0397,-0.0286,0.0336,-0.009,0.0165,0.0011,-0.0057,0.0062,0.0353,0.0296,0.0065,0.0171,-0.0597,0.0167,-0.0067,-0.0215,0.0116,0.0032,0.0014,-0.0435,0.0116,0.0326,0.0311,-0.04,0.0276,0.0606,0.0142,0.0131,-0.0251,-0.0038,-0.0298,-0.0158,0.0143,0.0196,0.0271,-0.0357,0.024,0.0206,0.0223,0.0231,-0.0011,0.0926,-0.0097,-1.0455,-0.0149,-0.0448,-0.0309,0.0458,0.001,0.0186,-0.0172,-0.0379,-0.0478,-0.0249,-0.4162,0.0145,-0.0401,-0.0349,-0.0589,-0.0572,-0.0433,0.091,0.0269,-0.0303,0.0619,0.0705,0.0364,0.2358,-0.0252,-0.1232,-0.0156,-0.0018,-0.0148,0.072,0.0056,0.0711,-0.0309,-0.0492,0.132,0.0519,-0.0196,-0.0436,-0.0767,0.0776,-0.0169,-0.0011,-0.0031,0.0369,0.0355,-0.0167,-0.0333,-0.7686,0.0047,0.0636,0.0254,-0.0827,0.0037,0.0108,-0.0166,-0.0109,0.0003,0.0017,-0.0043,-0.0655,0.0174,-0.0091,0.0513,-0.0071,0.0709,-0.0395,-0.0045,0.0553,-0.0003,-0.0013,-0.0011,-0.1398,0.0499,0.0515,0.0362,0.0124,-0.0037,-0.0901,0.0035,0.063,0.0473,0.0322,-0.1794,-0.0402,0.0705,0.0072,0.1145,-0.0312,-0.0047,0.0221,-0.0081,-0.015,-0.0503,-0.0195,-0.0189,-0.4624,0.0673,0.0012,0.0562,0.1197,-0.081,0.0124,0.0339,-0.0267,0.014,0.0878,2.0968,-0.007,-0.0029,-0.0292,-0.0522,0.2407,-0.0044,0.003,-0.0112,-0.012,0.0382,0.0022,0.0335,0.1196,0.0017,0.0318,0.0087,-0.0291,0.0184,-0.0104,-0.0096,-0.3235,0.0362,0.0047,-0.0358,-0.0188,-0.3666,-0.0033,-0.4055,0.1244,-0.0341,-0.0378,0.0257,0.0243,-0.1435,0.0021,0.0486,-0.407,0.0272,-0.0325,0.0296,0.0386,0.0016,0.0644,0.0338,-0.0387,-0.0166,0.0116,1.4858,0.0257,0.0455,0.0408,0.0024,0.0903,0.0008,-0.045,0.0215,-0.0259,-0.0178,0.0405,-0.0138,-0.2837,-0.0153,-0.0503,-0.0383,-0.0166,-0.0206,0.0236,-0.0253,-0.1185,-0.0275,-0.0304,0.2987,0.0193,-0.1155,0.0182,-0.1425,0.0701,0.0074,0.0141,0.0023,-0.0121,-0.012,0.0052,0.0139,-0.0788,-0.0065,-0.0037,-0.0112,-0.0037,-0.0107,0.0021,0.0016,0.0106,-0.011,-0.0104,-0.0439,0.0414,0.0019,0.0026,-0.0114,0.0655,0.0132,-0.0546,-0.0175,-0.0159,-0.027,-0.0084,0.0215,0.0938,0.0034,-0.0272,-0.0045,0.0055,-0.0054,0.0079,-0.017,0.0157,-0.0153,-0.028,-0.0696,-0.0187,-0.015,0.014,-0.0279,-0.0196,-0.0044,-0.0113,0.0128,0.0103,2.976,-2.4756,-1.6277,-1.9357,-1.2934,-0.1763,1.2721,-4.6376,1.0321,3.2982,-2.3837,-1.0159,1.4314,-0.1331,-0.1499,-0.848,0.411,-1.9096,1.0932,1.1359,1.2078,-0.0298,1.2223,1.9701,-1.9184,1.6127,-0.0544,-1.7811,0.9597,1.7412,1.3049,1.8382,0.5297,-1.1887,-0.6136,1.7336,0.0371,1.0471,-2.0935,-0.8687,-0.5121,0.4396,2.0224,1.8133,0.7132,0.3779,0.5554,-0.5926,-2.1917,-0.0146,0.0108,-0.1561,1.6939,-2.3557,-1.2332,-0.4536,-1.0657,-1.9302,0.3503,1.9273,1.0939,-1.6724,-0.1267,2.0805,-2.1621,-0.0117,1.7797,-1.3451,-1.8472,1.3224,0.4756,-0.7933,1.8307,-1.0939,-1.6296,-0.3568,-1.5921,0.0016,-1.4175,-0.9032,-1.3191,-0.9372,1.5722,-1.401,1.5746,-1.2223,-0.874,1.697,-2.1656,-2.2724,0.8386,0.2899,-3.7723,-2.2406,-2.1486,2.0554,0.0004,0.0039,-0.0051,0.1429,0.0168,-0.0216,-0.0074,0.0143,0.0074,0.0261,-0.0057,-0.0131,0.0137,0.0288,-0.0082,-0.0059,-0.0239,-0.0191,-0.0101,-0.0201,-0.0059,0.0089,-0.0214,0.0295,0.0121,0.0163,0.016,-0.0752,0.0243,0.0224,-0.0022,0.0002,-0.0295,0.021,0.022,-0.0007,0.0055,-0.0057,0.0579,-0.0038,0.0161,0.0029,0.0027,0.0076,0.0061,0.0048,-0.0043,-0.0095,0.004,0.0377,-0.0335,0.0304,-0.0103,-0.0069,0.017,0.0104,0.0441,-0.0069,-0.0231,-0.0031,-0.0118,0.0095,-0.0806,-0.0417,0.0155,-0.0213,-0.0265,0.0334,-0.0316,-0.0192,0.0182,-0.0359,0.003,0.0241,0.0013,-0.0069,-0.0316,-0.0666,-0.0068,-0.0234,-0.0113,-0.0082,0.0423,-0.0033,0.0378,0.0165,0.0663,-0.036,0.0096,0.0142,-0.0005,0.0125,-0.0279,0.0128,0.0308,-0.0008],
        b2: [0.3879,0.6319,0.9643,0.0554,0.0951,0.0009,-2.0765,-0.489,-0.1064,-0.061],
    };

    constructor(weights) {
        const w = weights || BikeNN.WEIGHTS;
        this.w = w;
        this.h = new Float32Array(BikeNN.NHID);
        this._t1 = new THREE.Vector3();
        this._t2 = new THREE.Vector3();
        this._t3 = new THREE.Vector3();
    }

    // ---- feature extraction (shared with the offline dataset generator) ----
    static featurize(bike, terrain, input, out) {
        out = out || new Float32Array(BikeNN.NIN);
        const R = terrain.R;
        const up = bike.up;
        const speed = bike.vel.length();
        const vRad = bike.vel.dot(up);
        const rNow = bike.pos.length();
        const gNow = terrain.radiusAtXYZ(bike.pos.x, bike.pos.y, bike.pos.z);
        const alt = rNow - gNow - (CFG.WHEEL_R + CFG.SUS_REST);
        const t1 = BikeNN._s1 || (BikeNN._s1 = new THREE.Vector3());
        const t2 = BikeNN._s2 || (BikeNN._s2 = new THREE.Vector3());
        const t3 = BikeNN._s3 || (BikeNN._s3 = new THREE.Vector3());
        const fwd = bike.fwdFlat(t1);
        const d0 = t3.copy(bike.pos).normalize();
        const right = t2.crossVectors(up, fwd).normalize();
        const ahead = (arc) => {
            const a = arc / R, ca = Math.cos(a), sa = Math.sin(a);
            const d = BikeNN._s4 || (BikeNN._s4 = new THREE.Vector3());
            d.copy(d0).multiplyScalar(ca).addScaledVector(fwd, sa).normalize();
            return terrain.radiusAt(d) - gNow;
        };
        const sideAt = (arc) => {
            const a = arc / R, ca = Math.cos(a), sa = Math.sin(a);
            const d = BikeNN._s5 || (BikeNN._s5 = new THREE.Vector3());
            d.copy(d0).multiplyScalar(ca).addScaledVector(right, sa).normalize();
            return terrain.radiusAt(d) - gNow;
        };
        const h8 = ahead(8), h20 = ahead(20), h40 = ahead(40);
        const hR = sideAt(10), hL = sideAt(-10);
        const cl = (v) => Math.max(-3, Math.min(3, v));
        let o = 0;
        out[o++] = cl(speed / 50);
        out[o++] = cl(vRad / 10);
        out[o++] = cl(bike.vel.dot(fwd) / 50);
        out[o++] = cl(bike.vel.dot(right) / 15);
        out[o++] = cl(alt / 8);
        out[o++] = bike.contacts[0] ? 1 : -1;
        out[o++] = bike.contacts[1] ? 1 : -1;
        out[o++] = cl(bike.pitch / 1.5);
        out[o++] = cl(bike.pitchRate / 5);
        out[o++] = cl(bike.yawRate / 2);
        out[o++] = cl(bike.roll / 0.4);
        out[o++] = cl((bike._slopeF || 0) / 0.5);
        out[o++] = cl((bike._slopeR || 0) / 0.5);
        out[o++] = cl((bike.sink || 0) * 2);
        out[o++] = input.throttle || 0;
        out[o++] = input.brake || 0;
        out[o++] = input.steer || 0;
        out[o++] = input.lean || 0;
        out[o++] = input.boost ? 1 : 0;
        out[o++] = bike.boostFuel;
        out[o++] = bike.crashed ? 1 : 0;
        out[o++] = bike.air ? 1 : 0;
        out[o++] = cl(h8 / 6);
        out[o++] = cl(h20 / 10);
        out[o++] = cl(h40 / 18);
        out[o++] = cl((hR - hL) / 8);
        out[o++] = cl((bike.groundTime || 0) / 0.3);
        out[o++] = input.hop ? 1 : 0;
        return out;
    }

    // local ground slope (pitch, radians, + = rises ahead) along the heading,
    // averaged over +-8 m of arc — used both as a network target and by the
    // rider's slope-aware attitude target
    static groundPitch(bike, terrain) {
        const R = terrain.R;
        const up = BikeNN._g1 || (BikeNN._g1 = new THREE.Vector3());
        const fwd = bike.fwdFlat(BikeNN._g2 || (BikeNN._g2 = new THREE.Vector3()));
        const d = BikeNN._g3 || (BikeNN._g3 = new THREE.Vector3());
        up.copy(bike.pos).normalize();
        const a = 8 / R, ca = Math.cos(a), sa = Math.sin(a);
        d.copy(up).multiplyScalar(ca).addScaledVector(fwd, sa).normalize();
        const hF = terrain.radiusAt(d);
        d.copy(up).multiplyScalar(ca).addScaledVector(fwd, -sa).normalize();
        const hB = terrain.radiusAt(d);
        return Math.atan2(hF - hB, 16);
    }

    // target state of the real bike (same normalisation as the outputs)
    static target(bike, terrain, out) {
        out = out || new Float32Array(BikeNN.NOUT);
        const up = bike.up;
        const g = terrain.radiusAtXYZ(bike.pos.x, bike.pos.y, bike.pos.z);
        const alt = bike.pos.length() - g - (CFG.WHEEL_R + CFG.SUS_REST);
        const cl = (v) => Math.max(-3, Math.min(3, v));
        const fwd = bike.fwdFlat(BikeNN._t1 || (BikeNN._t1 = new THREE.Vector3()));
        const side = BikeNN._t2 || (BikeNN._t2 = new THREE.Vector3());
        side.crossVectors(up, fwd).normalize();
        out[0] = cl(bike.vel.length() / 50);
        out[1] = cl(bike.vel.dot(up) / 10);
        out[2] = cl(alt / 8);
        out[3] = cl(bike.pitch / 1.5);
        out[4] = cl(bike.pitchRate / 5);
        out[5] = cl(bike.yawRate / 2);
        out[6] = bike.air ? 1 : 0;
        out[7] = bike.crashed ? 1 : 0;
        out[8] = cl(bike.vel.dot(side) / 15);
        out[9] = cl(BikeNN.groundPitch(bike, terrain));
        return out;
    }

    forward(feat) {
        const w = this.w, H = BikeNN.NHID, O = BikeNN.NOUT;
        if (!w.W1 || w.W1.length !== H * BikeNN.NIN) return null;
        const h = this.h;
        for (let j = 0; j < H; j++) {
            let s = w.b1[j];
            const off = j * BikeNN.NIN;
            for (let i = 0; i < BikeNN.NIN; i++) {
                const x = feat[i] * (w.inScale ? w.inScale[i] : 1) + (w.inBias ? w.inBias[i] : 0);
                s += w.W1[off + i] * x;
            }
            h[j] = Math.tanh(s);
        }
        const out = new Float32Array(O);
        for (let k = 0; k < O; k++) {
            let s = w.b2[k];
            const off = k * H;
            for (let j = 0; j < H; j++) s += w.W2[off + j] * h[j];
            if (k === 6 || k === 7) {
                out[k] = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, s))));
            } else out[k] = Math.max(-3, Math.min(3, s));
        }
        return out;
    }

    // human-readable prediction in physical units
    predict(bike, terrain, input) {
        const feat = BikeNN.featurize(bike, terrain, input, this._f || (this._f = new Float32Array(BikeNN.NIN)));
        const y = this.forward(feat);
        if (!y) return null;
        const S = BikeNN.OUT_SCALE;
        return {
            speed: y[0] * S[0],
            vRad: y[1] * S[1],
            alt: y[2] * S[2],
            pitch: y[3] * S[3],
            pitchRate: y[4] * S[4],
            yawRate: y[5] * S[5],
            air: y[6],
            crashed: y[7],
            pCrashed: y[7],
            pAir: y[6],
            vSide: y[8] * S[8],
            groundPitch: y[9] * S[9],
        };
    }
}

// Model-predictive rider on top of the learned behaviour model. The network
// scores a small set of control variations around a stable baseline:
//   throttle 1, steer into the side-slip, and (in the air) a lean chosen by a
//   short ballistic simulation of the pitch so that the residual rotation at
//   touchdown matches the physics landing rule:
//       over = (pitch - groundSlope) + pitchRate * 0.25
// The NN then picks throttle/brake/steer by predicting speed, side-slip,
// attitude vs the future ground slope and crash risk 0.25 s ahead.
class BikeBrain {
    constructor(nn) {
        this.nn = nn || new BikeNN();
        this.timer = 0;
        this.ctl = { throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
        this.target = { throttle: 1, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
        this.lastPred = null;
        this._s1 = new THREE.Vector3();
        this._s2 = new THREE.Vector3();
        this._s3 = new THREE.Vector3();
        this._s4 = new THREE.Vector3();
        this._s5 = new THREE.Vector3();
    }

    // ballistic landing estimate + lean that nulls the touchdown residual
    _landingLean(bike, terrain) {
        const pos = bike.pos, up = bike.up, R = terrain.R;
        const g0 = terrain.radiusAtXYZ(pos.x, pos.y, pos.z);
        const alt = pos.length() - g0 - (CFG.WHEEL_R + CFG.SUS_REST);
        if (bike.contacts[0] || bike.contacts[1] || alt <= 0.02) return 0;
        const vRad = bike.vel.dot(up);
        const g = CFG.G;
        let t = (vRad + Math.sqrt(Math.max(0, vRad * vRad + 2 * g * alt))) / g;
        t = Math.min(1.6, Math.max(0.02, t));
        const fwd = bike.fwdFlat(this._s1);
        const vFwd = Math.max(0, bike.vel.dot(fwd));
        const arc = vFwd * t, a = arc / R, ca = Math.cos(a), sa = Math.sin(a);
        const landUp = this._s2.copy(up).multiplyScalar(ca).addScaledVector(fwd, sa).normalize();
        const a2 = 8 / R, c2 = Math.cos(a2), s2 = Math.sin(a2);
        const d = this._s3.copy(landUp).multiplyScalar(c2).addScaledVector(fwd, s2).normalize();
        const hF = terrain.radiusAt(d);
        d.copy(landUp).multiplyScalar(c2).addScaledVector(fwd, -s2).normalize();
        const gpLand = Math.atan2(hF - terrain.radiusAt(d), 16);
        let bestLean = 0, bestErr = 1e9;
        const p0 = bike.pitch, pr0 = bike.pitchRate, ws0 = bike.weightShift || 0;
        for (let li = -10; li <= 10; li++) {
            const lean = li / 10;
            let p = p0, pr = pr0, ws = ws0;
            const steps = Math.max(1, Math.round(t / 0.02)), h = t / steps;
            for (let k = 0; k < steps; k++) {
                ws += (lean - ws) * Math.min(1, 7 * h);
                pr += ws * 9.5 * h;
                pr -= pr * (lean !== 0 ? 0.5 : 2.4) * h;
                pr = Math.max(-8.5, Math.min(8.5, pr));
                p += pr * h;
            }
            let miss = p - gpLand;
            miss = ((miss + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
            const err = Math.abs(miss + pr * 0.25) + Math.abs(lean) * 0.04;
            if (err < bestErr) { bestErr = err; bestLean = lean; }
        }
        return bestLean;
    }

    control(bike, terrain, dt) {
        this.timer -= dt;
        if (this.timer <= 0) {
            this.timer = 0.05;                    // re-plan 20 times per second
            const up = bike.up;
            const fwd = bike.fwdFlat(this._s2);
            const left = this._s1.crossVectors(up, fwd);
            const vSide = bike.vel.dot(left);
            const slopePitch = BikeNN.groundPitch(bike, terrain);
            const slopeSide = Math.atan(bike._slopeR || 0);
            const baseSteer = THREE.MathUtils.clamp(-vSide * 0.24, -0.7, 0.7);
            const air = !bike.contacts[0] && !bike.contacts[1];
            const airLean = air ? this._landingLean(bike, terrain) : 0;
            // downhill speed management: long descents at 40 m/s launch the
            // bike off every ripple and every landing is a dice roll
            const speed = bike.vel.length();
            let bThr = 1, bBrk = 0;
            if (!air && slopePitch < -0.15 && speed > 28) { bThr = 0.25; bBrk = 0.15; }
            const base = { throttle: bThr, brake: bBrk, steer: baseSteer,
                           lean: airLean, hop: false, boost: 0 };
            let best = base, bestScore = -1e9, bestPred = null;
            const pBase = this.nn.predict(bike, terrain, base);
            const overBase = pBase
                ? (pBase.pitch - pBase.groundPitch) + pBase.pitchRate * 0.25 : 0;
            // the neural model supervises the baseline: on a normal line it
            // leaves the stable controls alone; only when it forecasts a
            // crash or a bad touchdown attitude does it search for a safer
            // throttle / brake / steering blend.
            const risky = !pBase || pBase.pCrashed > 0.4 || Math.abs(overBase) > 0.8;
            const tryCand = (c) => {
                const p = this.nn.predict(bike, terrain, c);
                if (!p) return;
                let score = Math.min(p.speed, 55);
                score += c.throttle * 3.0;
                score -= p.pCrashed * 150;
                score -= Math.abs(p.pitch - p.groundPitch) * 8;
                const over = (p.pitch - p.groundPitch) + p.pitchRate * 0.25;
                score -= Math.abs(over) * 12;
                score -= Math.abs(p.vSide) * 0.5;
                score -= Math.abs(c.steer - baseSteer) * 1.0;
                const leanNeed = Math.abs(slopeSide + 0.35 * Math.atan2(
                    Math.max(0, bike.vel.dot(fwd)) * p.yawRate, CFG.G));
                score -= Math.max(0, leanNeed - CFG.LEAN_MAX * 0.9) * 30;
                score -= c.brake * 2.0;
                if (c === base) score += 2.0;
                if (score > bestScore) { bestScore = score; best = c; bestPred = p; }
            };
            if (pBase) tryCand(base);
            if (risky) {
                for (const ds of [-0.3, 0.3]) {
                    const st = THREE.MathUtils.clamp(baseSteer + ds, -1, 1);
                    tryCand({ throttle: 1, brake: 0, steer: st, lean: airLean, hop: false, boost: 0 });
                    tryCand({ throttle: 0.55, brake: 0, steer: st, lean: airLean, hop: false, boost: 0 });
                }
                tryCand({ throttle: 0.55, brake: 0, steer: baseSteer, lean: airLean, hop: false, boost: 0 });
                tryCand({ throttle: 0, brake: 0, steer: baseSteer, lean: airLean, hop: false, boost: 0 });
                tryCand({ throttle: 0, brake: 0.45, steer: baseSteer, lean: airLean, hop: false, boost: 0 });
                if (air) {
                    for (const dl of [-0.5, 0.5]) {
                        tryCand({ throttle: 1, brake: 0, steer: baseSteer,
                                  lean: THREE.MathUtils.clamp(airLean + dl, -1, 1),
                                  hop: false, boost: 0 });
                    }
                }
            } else {
                // predicted safe: optionally use boost on flat ground
                if (Math.abs(slopePitch) < 0.12 && bike.boostFuel > 0.3 && !bike.boostVis
                    && pBase && pBase.pCrashed < 0.05) {
                    tryCand({ throttle: 1, brake: 0, steer: baseSteer,
                              lean: airLean, hop: false, boost: 1 });
                }
            }
            if (!bestPred) bestPred = pBase;
            this.target.throttle = best.throttle;
            this.target.brake = best.brake;
            this.target.steer = best.steer;
            this.target.lean = best.lean;
            this.target.boost = best.boost;
            this.target.hop = false;
            this.lastPred = bestPred || this.lastPred;
        }
        // smooth blending between re-plans (no discrete staircase on slopes)
        const k = Math.min(1, 20 * dt);
        const c = this.ctl, t = this.target;
        c.throttle += (t.throttle - c.throttle) * k;
        c.brake += (t.brake - c.brake) * k;
        c.lean += (t.lean - c.lean) * k;
        c.steer += (t.steer - c.steer) * k;
        c.boost = t.boost;
        c.hop = false;
        return c;
    }
}
