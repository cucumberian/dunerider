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
        inScale: [4.03626,2.11591,4.01448,9.25423,2.36578,1.05729,1.08029,1.39482,2.39543,8.28713,2.26975,3.67342,2.96974,3.77279,2.20594,3.89951,3.17482,1.85147,3.19065,8.5736,5.87505,2.06357,2.75008,2.06556,2.2915,1.54316,0.66912,3.74903],
        inBias: [-1.33045,-0.10404,-1.25528,0.12596,-0.47143,0.34637,0.41133,-0.03423,0.0237,0.0012,0.02273,-0.12701,-0.02831,-0.66719,-1.51688,-0.35431,-0.00454,0.01994,-0.34976,-8.12358,-0.17333,-0.76967,-0.02253,-0.01837,-0.00529,-0.01944,0.10208,-0.28666],
        W1: [-0.6134,-0.1493,0.3818,0.057,-2.7097,-0.1361,0.1116,3.671,1.1865,0.0392,0.0755,0.1702,0.0008,0.0399,0.1755,0.2496,-0.0195,0.3955,0.0851,-0.1573,-1.2328,0.3415,1.346,-0.1965,-0.1588,0.0517,-0.1793,0.1783,0.4948,-0.8218,0.201,0.0343,-2.3981,0.6719,-0.1118,0.1147,-0.1149,0.1014,-0.0425,-0.2835,-0.1358,-0.3347,0.2525,-0.0149,-0.1991,0.0311,-0.0612,0.1326,-0.1269,0.2977,1.6881,-0.4138,0.449,0.2668,-0.171,-0.1893,0.0609,0.6838,-0.6914,0.4345,-1.4997,0.6469,0.1407,-0.3325,0.9372,0.5881,-0.0866,0.4604,-0.3178,0.9453,0.1238,0.2217,-0.2496,-0.2916,0.039,-0.1786,0.3039,-0.0717,-1.3381,-0.2175,0.1105,-0.2061,0.2052,-0.3123,0.1009,-0.2155,-0.1599,0.0035,-0.2664,-0.037,0.0369,-0.0559,-0.0672,0.0194,0.0164,-0.0196,0.0231,-0.0316,0.001,0.0119,0.0013,-0.0194,-0.0067,-0.001,0.0452,-0.0006,0.0725,0.05,-0.0184,0.0306,-0.0222,0.0362,0.4552,-2.3492,-0.2249,-0.2439,-2.1893,0.7373,-0.015,0.265,-0.1331,-0.1577,0.0544,-0.1232,-0.0941,0.1169,0.0857,0.0517,-0.1811,-0.2202,-0.1329,0.1011,0.0695,0.056,0.1737,-0.1096,0.3499,-0.3953,0.398,-0.077,0.7342,-0.0907,0.7133,-0.2017,1.6197,0.6769,0.8049,0.0417,-0.1054,-0.2088,0.2043,0.382,-0.0448,0.2678,0.3016,0.1317,-0.0856,-0.2352,0.0037,-0.023,-0.2717,0.0304,-0.88,-0.0849,0.18,0.0308,1.1805,-1.4403,0.0727,0.0276,1.4983,-0.1547,0.0769,-0.4333,0.0717,-0.4165,0.981,-0.1594,-0.0257,-0.1383,0.3765,-0.8448,-0.1828,-0.0785,0.1324,0.27,0.1976,0.2637,-0.6615,0.4065,0.3848,0.3827,0.008,-0.2111,0.0656,0.0365,-0.0481,0.0935,0.0382,0.0601,1.0776,1.5567,1.2369,0.0015,-0.209,0.0714,0.0197,-0.0428,-0.0228,0.3439,0.0613,0.0173,0.014,0.0219,0.001,-0.016,-0.0058,0.9469,-0.0383,0.001,-0.0183,-0.0052,5.7673,-2.0681,0.107,-0.1518,0.1262,0.2694,1.4022,0.2322,0.8201,1.5615,0.383,-0.1338,-0.2003,-0.0469,-0.2558,-0.3598,0.0319,0.0025,0.0625,-0.0328,0.9978,-0.0535,0.1377,-0.2434,0.7815,-0.1269,-0.1467,-0.0381,0.3984,0.3128,-0.0349,0.3753,0.0398,0.3514,1.5843,-0.1595,-0.0482,-3.2898,-1.7931,0.2779,0.0415,-0.0464,0.0411,-0.9876,-0.1738,-0.2341,0.0426,-0.1667,0.1181,-0.0163,0.4862,0.0046,0.9496,-0.0819,0.0193,0.1392,-0.0942,-0.0326,0.6041,-0.8428,-0.0383,0.1504,0.1889,0.2373,0.1851,-0.2526,0.149,-0.089,-0.3707,0.3956,-0.3607,-0.3358,-0.4664,-0.1933,0.11,-0.0031,0.0594,-0.1869,-1.2899,-0.1901,-0.9282,-0.3933,-0.1376,-0.014,0.0634,0.1408,1.3148,-0.6804,0.244,0.2199,-3.0949,-0.4232,-0.3053,-0.5654,0.3625,-0.1768,-0.2974,-0.0001,-0.0852,-0.7671,0.058,-0.0957,-0.0353,0.0906,-0.218,0.4519,1.3637,0.6604,0.1508,-0.0727,0.1121,-0.1357,-0.3534,-0.1471,-0.0312,0.3683,0.5532,0.0235,1.5861,-0.7808,-0.669,0.4981,-0.0372,0.1235,0.0104,0.149,0.2137,0.7939,-0.0669,0.0523,0.0046,-0.223,0.1593,-0.1414,0.4283,-0.2389,-1.5924,-0.2214,-0.0801,-0.642,-0.069,0.0044,0.4695,0.2695,0.0857,-0.1443,0.594,0.3607,-0.4021,0.6869,-0.537,-0.1382,0.0138,-0.2401,0.1273,0.6226,-0.1598,-0.2763,-0.1038,0.1745,-0.049,-0.0965,-0.1534,0.0363,-0.4364,-0.3391,0.3338,0.2547,-1.8394,0.2378,-0.1452,0.2653,-0.0744,-0.0125,0.2602,1.1521,0.9376,0.6363,0.6503,0.1787,0.0208,-0.0302,-0.177,0.3397,0.0755,-0.1905,-0.1544,-0.0738,0.0387,-0.1097,-0.2002,0.108,-0.1378,-0.0522,0.0253,-0.017,0.3942,-1.7786,-0.1546,-0.8129,0.1887,-0.6277,0.1317,-0.2157,-0.013,0.0915,0.5053,0.7289,0.4053,-0.0895,0.0485,-0.2037,-0.4043,0.9346,-0.0104,0.4297,-0.8416,0.1562,0.4744,-0.2353,-0.2294,0.1803,0.2991,0.5423,-0.0374,0.2001,0.3155,-0.5225,0.1628,0.1143,-4.4512,0.4982,0.1464,-3.5123,-0.6945,-0.0573,-0.1794,-0.0724,-0.2413,0.1737,0.1905,0.1444,0.099,-0.08,0.1711,-0.0127,-0.7827,0.0041,-0.5327,-0.0069,0.0322,0.2066,-0.0986,-0.188,0.3467,0.0949,-0.1331,-0.0341,0.5134,0.0004,0.5645,-3.15,-1.7009,0.0719,0.2104,0.1334,0.371,0.9584,-0.1412,0.0775,-0.0334,-0.2121,-0.01,-0.0875,-0.7983,-0.0585,1.0902,-0.1267,-0.2841,0.3703,0.0768,-0.0702,0.2677,-0.3196,0.8562,0.064,-0.7099,0.303,-0.1666,-0.2809,0.1157,0.0638,-0.1114,-0.3393,-0.3433,-0.072,0.0312,-0.0399,-0.0004,-0.0931,-0.0852,0.1247,-0.1832,-0.1053,-0.1582,0.0937,-0.0046,-0.0928,0.2509,-0.3718,0.396,0.2906,0.4909,-0.2809,2.6527,-0.5264,0.2964,-0.6001,-0.7405,-0.3706,-0.0355,0.249,0.3973,-0.7959,-0.3598,-0.0867,-0.01,0.6341,0.6423,-0.2539,0.2599,-0.7012,0.2827,-0.0166,-0.3639,0.3434,0.402,-0.1453,-0.623,-0.0747,-0.5612,-0.6521,-0.4885,-0.0892,-0.0061,0.1124,-0.1677,-0.21,-0.6252,-0.0588,-0.3157,-0.1244,-0.5526,-0.3508,0.2263,0.1078,0.078,-0.3117,-0.6829,-0.0515,-0.711,-0.0763,0.0479,-0.7502,-0.1777,-0.0653,-0.2267,-0.0381,0.2686,0.0198,0.2623,0.0146,0.0357,-0.0471,-0.1249,-0.0115,-0.0229,0.0002,-0.0464,0.0237,-0.0249,0.0007,0.012,-0.0786,0.0101,0.0052,-0.0945,-0.0404,-0.0771,-0.0258,-0.0005,-0.0061,0.0453,-0.1305,-0.7007,0.4335,-0.0644,0.5861,0.6427,-0.0976,-0.29,-0.1585,0.2949,0.0225,-0.0349,-0.0364,0.2691,0.3175,-0.3947,-0.1609,0.0145,-0.1034,-0.092,-0.0454,-0.069,-0.1594,0.7904,-0.3705,0.1584,-0.2121,0.0714,-0.6381,-0.2322,0.346,-0.0661,0.2329,2.2978,0.491,0.3133,0.3282,-0.1394,0.2314,0.0206,-0.2181,-0.175,-0.2223,0.1933,1.2734,-0.1026,0.3535,0.0057,0.0393,-1.2161,1.3976,-0.6529,-0.157,0.1507,0.2867,-0.1605,-0.6763,0.3137,-0.0569,-0.0675,-0.0416,-3.976,0.2828,0.8447,0.3766,-0.0937,0.0789,0.0968,-0.0199,0.3029,-1.9563,-0.2796,-0.0431,0.1243,0.0086,0.0752,0.0316,-0.025,0.1035,0.1361,0.3382,-0.3075,-0.1274,-0.5062,-0.03,0.222,0.5932,0.2871,0.0266,1.8136,0.4618,0.1021,0.0347,0.0532,0.6279,0.2757,-0.024,0.1263,1.6202,-0.0185,-0.0491,-0.1739,0.2596,-0.2192,0.5579,-1.5059,-0.3976,-0.52,-0.1252,-0.2649,-0.2728,0.4252,0.1561,-0.4507,0.2712,-1.1635,0.4463,0.6066,0.7866,-0.1217,-0.1564,0.5903,-0.1313,-0.1903,0.0533,-0.1267,0.1412,0.0095,-0.343,0.1925,0.3234,-0.4589,-0.267,-0.3635,0.798,-0.5357,-0.1432,-0.2161,-0.1392,0.092,0.4586,0.0283,0.3013,-0.3396,-0.0075,-0.4609,-0.0985,-0.1194,-0.2323,-0.0143,0.0474,0.0294,0.0034,0.1007,-0.0524,0.089,0.0396,0.0391,0.0276,-0.0097,-0.0186,-0.6668,-0.0232,0.0889,0.1664,-0.0068,0.1085,-0.2265,-1.7109,0.2672,-0.4395,0.1978,-0.0029,0.3718,-0.0321,0.3458,0.087,-0.147,-0.1646,0.2257,0.2215,0.5526,-0.2255,1.0959,-0.3395,-0.2194,-0.1159,0.0002,0.4585,-0.6329,0.1515,-0.2597,-0.116,0.3295,0.4303,0.0633,-0.8496,-0.1978,0.2385,0.4891,0.297,4.1466,-0.686,-1.289,-0.3332,-0.0455,0.0004,0.17,0.765,-0.0603,1.2718,-0.2287,0.0282,-0.0022,0.0212,0.0131,-0.0537,0.1586,0.0251,-1.5694,-0.4746,0.0692,-0.0626,0.1692,-0.1687,-0.0094,0.7748,1.0323,0.1117,2.8931,-0.029,-2.0773,-0.3661,0.2454,0.0499,0.066,-0.0396,0.0122,0.2629,0.0258,0.0071,-0.0974,-0.089,-0.0038,-0.29,0.0084,-0.1951,0.0176,0.4201,-0.129,0.0375,0.5352,0.0192,0.0314,0.0234,0.2829,-0.0997,3.7744,-0.7964,-0.9891,0.8445,-0.1216,0.0892,0.2005,-0.0875,0.054,-0.1008,0.0477,0.1425,0.0588,0.1352,0.1141,-0.1325,0.1018,-0.115,-0.0688,-0.0602,0.1234,-0.1944,-0.7176,-0.713,0.2445,-0.037,0.2117,-0.4349,-0.472,0.3297,-0.2702,1.6624,0.5388,0.4756,0.1529,-0.0797,0.3837,-0.1454,-0.6053,-0.271,0.2143,-0.5564,-0.2464,-0.4029,-0.7134,-0.1319,0.6378,0.0267,-0.4212,0.1867,-0.1514,-0.3221,0.7615,-0.2312,0.1845,0.4895,0.1559,-0.0884,-0.105,0.0553,-0.3074,0.248,-0.0069,-0.1565,0.1772,-0.3318,-0.171,-0.1751,-0.4734,-0.2173,0.2434,0.1312,-0.2552,-0.3649,-0.0344,-0.3133,0.088,-0.7252,-0.1961,0.3803,0.2219,0.2941,0.6917,0.2274,-0.0948,-0.564,-0.4352,0.2241,-0.1691,-0.5228,-0.6277,-0.2313,-0.6823,-0.2745,-0.1073,0.233,-0.2079,0.2714,0.1299,0.5637,0.9541,-0.3912,1.7243,0.6152,-0.1868,0.2979,0.4121,-0.0325,0.076,0.2852,-0.2496,-0.1048,0.3052,0.662,0.8169,-0.5491,0.1363,0.0571,-0.0107,0.0152,-0.1311,0.1135,0.0677,-0.1186,-0.1155,0.0329,-0.027,-0.0412,0.0053,0.0613,-0.1088,0.164,-0.0808,0.0384,0.52,0.3868,-0.5963,0.4342,0.2518,0.0493,0.9805,-0.5887,-0.0354,-0.0337,-0.4092,-0.157,-0.6154,-0.6107,-1.0295,0.2333,0.7205,-0.8506,-0.6068,0.8285,0.2399,-0.3263,-0.0971,-0.1025,1.0568,0.3313,-0.1751,0.1519,0.5887,-0.2408,-0.7024,0.2965,-0.4239,-0.281,-0.1562,-0.4533,0.3764,1.1414,-0.162,-0.0141,0.326,0.0738,-0.5552,1.0546,-0.251,-0.0362,-0.4087,-0.4629,0.3859,0.6963,-0.9023,-0.0484,-0.1571,-0.606,0.4123,-0.9261,-1.015,0.3141,0.0209,-0.4733,-0.0414,-0.058,-0.0338,-0.1238,-0.112,-0.3433,0.4672,0.0803,0.1669,0.0274,0.1348,-0.0585,0.1297,0.0539,-0.0149,0.2291,0.0132,-0.0228,-0.6907,-0.1914,-0.0548,0.2697,-0.1183,0.0708,0.1958,-1.232,-0.3514,-0.1107,0.2468,-0.2587,0.2734,0.2271,-0.3516,0.0004,0.2348,-0.1577,0.2192,0.3921,0.8063,-0.2807,0.2707,-0.3876,-0.2646,-0.6257,-0.0037,-0.0212,0.2937,-0.4168,0.1588,-0.3697,-0.4647,-0.1043,0.316,-0.7432,0.4214,0.1041,0.0623,0.1382,-2.2375,0.5757,-0.3417,-0.3738,0.5457,0.0126,0.0758,-0.0458,-0.2967,0.2887,-0.3281,-0.0797,0.1166,0.5001,0.0391,0.1125,-0.3052,-1.1646,0.4791,0.1957,-0.0293,-0.2173,-0.1168,-1.1137,-0.2493,0.3255,0.2883,0.2324,0.7211,-0.4954,0.3925,3.0257,2.0175,0.0282,-0.0893,-0.0193,-0.3239,-0.0904,-0.1881,-0.0639,-0.2172,0.289,-2.6031,0.2337,-0.877,-0.1439,-0.6492,-0.1148,0.5035,0.1174,0.0733,-0.0929,0.1613,-0.2387,0.8571,-0.2926,3.1696,-0.0838,-0.1105,-0.1364,-0.1894,0.0818,0.013,0.033,-0.0935,-0.6723,0.0793,0.1346,0.0284,-0.1853,-0.1857,-0.091,0.4309,0.4103,0.3051,0.4643,-0.2412,-0.2747,-0.728,0.0569,-0.407,0.3664,-0.2745,1.119,0.1767,-0.1008,0.0453,0.1191,0.4571,-0.3054,0.4263,-0.3084,0.1245,-0.1884,-0.1275,-0.9886,-0.4659,0.0909,0.2156,0.4013,1.1993,0.7295,-0.2042,-0.1544,-0.067,-0.5402,-0.5953,1.5088,-0.2465,-0.2956,0.608,-0.4156,0.0378,-0.038,-0.3046,-3.6104,-2.7793,-0.5268,-0.1509,-0.1539,-0.5893,-0.1377,0.6283,0.4497,-0.1926,-0.0803,0.176,-0.1385,-0.708,0.0587,0.0219,0.1439,0.1582,0.2458,-0.0287,0.0199,0.1181,0.3857,0.3736,0.1577,2.7495,-0.4352,0.0027,-0.499,0.8692,0.5265,0.1816,-0.0994,-0.2536,-0.3242,-0.0733,0.2196,-0.2174,-0.0659,-0.3855,0.0554,-0.5686,0.224,0.1518,0.4363,-0.0061,-0.2128,0.698,-0.0498,0.1918,-0.6826,0.2014,0.0958,0.8298,0.3083,-0.2134,-0.1738,0.5713,-0.0912,0.3834,0.4841,0.2936,-0.2372,-0.1424,-0.0707,0.1119,0.1825,-0.068,-0.0085,0.1393,-0.6592,0.9775,0.6087,-0.6077,-0.1373,-1.5229,0.0027,0.5383,0.2053,0.7196,-0.0192,-0.6342,-0.2707,0.1887,1.9019,1.2205,0.3122,0.0354,-0.1178,-0.314,0.2678,-0.0429,-0.1315,0.6074,-0.426,0.0384,-0.5362,0.9359,0.1071,1.5213,0.3752,-0.2986,0.1045,-0.2182,-0.204],
        b1: [1.3505,-1.4976,-0.5851,1.1223,-0.6268,0.1243,1.2224,-1.6046,-0.5591,1.0645,0.9106,-0.8246,-0.4671,0.1542,0.4317,-0.1766,1.4661,-0.0337,-0.7662,0.7822,0.9756,-0.7193,-0.8666,-0.6629,-1.0882,1.4294,0.417,0.8477,0.6857,0.7173,1.1911,0.3329,0.9071,0.372,-0.8193,0.7403,-0.1071,0.5526,0.8574,-0.5,0.4867,0.8455,-0.4323,-1.102,1.4147,0.6197,0.6729,-1.1197],
        W2: [0.0239,0.0013,0.0052,-0.1701,0.0008,0.0429,0.0542,-0.0045,0.0077,-0.0147,0.0225,0.0309,0.0269,0.0484,0.01,-0.0314,0.0228,0.0229,0.0598,0.0255,-0.0339,-0.0174,-0.0361,-0.0117,-0.002,0.0196,-0.0229,-0.0092,0.0118,-0.0044,0.0035,-0.0241,0.0196,0.036,-0.0117,-0.0298,0.0047,-0.0271,-0.0538,-0.0339,0.0233,-0.0065,0.0236,-0.0226,0.0166,0.0254,0.0134,0.0359,-0.0109,0.0685,0.0294,-1.3248,-0.0695,-0.0051,0.0093,-0.0846,-0.0321,0.0076,-0.0388,-0.0333,-0.0379,0.0349,-0.0757,-0.0698,0.009,0.013,-0.0537,-0.0017,-0.077,-0.5425,-0.0962,-0.0495,0.0561,0.0396,-0.0345,0.6242,-0.1156,-0.0049,-0.0148,-0.0632,0.0259,-0.0244,0.0385,0.1796,-0.0031,-0.0204,-0.4237,0.0016,0.0075,0.0152,-0.0629,0.0286,-0.0226,-0.0105,-0.0314,0.0284,0.0082,-0.0009,-0.0315,-0.9733,0.0065,0.0029,0.0235,0.025,0.0081,0.013,-0.0092,-0.0245,0.0337,-0.0142,-0.0838,0.0367,-0.0465,-0.021,-0.0317,0.0052,-0.0039,0.6248,0.0522,0.0406,-0.0121,0.0151,0.018,-0.1871,0.0401,-0.0269,-0.0111,0.0613,0.0097,-0.0222,-0.0291,0.0968,0.0298,0.0023,0.0656,0.0256,-0.0084,-0.0,0.0204,-0.007,0.0023,0.0185,0.0236,-0.0141,0.0643,0.0313,-0.0477,-0.8641,0.0215,-0.0377,-0.0307,-0.0572,0.1257,-0.0204,-0.0313,-0.0584,-0.0727,-0.0231,0.3899,0.0212,-0.0599,-0.0312,-0.0237,0.0328,-0.0103,-1.0573,-0.0725,-0.0408,0.019,0.0879,-0.011,-0.297,-0.0359,0.102,0.0436,-0.2269,0.0456,0.0048,0.0099,-0.5817,-0.0049,0.0257,0.2686,-0.0329,-0.0471,0.1187,0.0568,0.0186,-0.0271,-0.0967,-0.0378,0.0388,0.0099,0.0171,-0.0076,-0.7409,0.0089,-0.0041,-0.0109,-0.0756,0.0272,0.0369,0.0397,0.0086,-0.0049,0.0253,0.1903,0.0605,-0.0294,0.0467,0.0086,0.0096,0.0191,-1.096,-0.005,-0.0041,0.0045,0.0695,0.0492,-0.2982,-0.0209,0.0187,0.0361,-0.0739,-0.0655,-0.0082,-0.0123,-0.1608,-0.0037,-0.0313,0.4194,-0.0444,0.0257,-0.0023,0.0102,0.0383,0.0206,-0.0248,0.0137,0.0126,0.0001,0.0443,0.0326,0.044,-0.0023,0.0042,-0.0327,-0.0308,-0.0134,-0.0158,-0.0171,0.0033,-0.0162,0.0249,0.0264,0.0318,-0.0007,0.0142,-0.0234,0.0111,-0.0197,-0.0748,-0.0009,0.024,0.0091,-0.017,-0.0231,0.0077,-0.012,0.0117,-0.0053,-0.0167,0.0045,0.0932,-0.0006,0.0076,0.0535,0.0194,0.0012,0.0602,-0.0164,0.0143,-0.0018,-0.0076,-0.0149,0.0424,-0.0142,-0.0432,0.3212,-1.9251,-1.7583,-2.0969,-1.6282,0.9276,1.1389,-4.6576,1.2371,3.301,-1.8608,-1.3678,1.68,-1.2257,0.5464,0.4891,-0.4256,-2.2608,2.1722,0.8679,1.1272,1.0972,1.9574,1.502,-1.9478,1.4996,-0.3426,-1.5004,0.8345,1.0376,2.2167,1.1405,-0.1734,-0.8899,-1.1634,0.1808,-0.0338,0.7775,-1.0905,0.2026,-1.5151,1.5253,1.779,0.2232,0.9777,0.4033,1.0311,-0.614,-3.6429,0.4393,0.6285,-0.1997,0.9297,-1.8101,-1.4818,-0.9501,-1.6187,-1.558,0.1928,2.29,-0.4378,-0.7881,-1.0026,1.5364,-3.0384,0.4607,-0.6204,-1.6797,-0.6084,0.6933,-0.4368,-1.0146,1.6593,-1.5153,-1.426,-0.2274,-1.3259,1.7363,-0.8312,1.5744,-1.6407,-1.2426,0.9372,-0.8797,1.7468,-1.5208,-0.5708,1.3783,-0.3241,-2.4216,-0.6406,1.4392,-2.5484,-1.3886,-1.5904,1.9992,0.0098,-0.0238,-0.003,0.1842,-0.0054,0.0123,-0.001,0.0407,0.0083,0.0122,0.0237,-0.0085,-0.0036,-0.0118,0.0042,-0.0414,0.0116,-0.0126,0.0015,-0.0024,-0.0472,0.062,0.0536,-0.0064,-0.0028,-0.0014,0.04,-0.0097,-0.0011,0.0082,-0.004,-0.02,-0.0252,0.01,0.0058,-0.0933,-0.022,-0.0248,0.0013,-0.047,0.0155,0.0153,-0.0193,0.0349,-0.0026,-0.0127,0.0016,0.009,0.035,0.0328,-0.021,0.1221,0.005,0.0117,0.0073,-0.0265,0.0334,0.0189,-0.0275,-0.0174,-0.0582,-0.0184,0.0006,-0.0073,-0.0254,0.0382,-0.0329,-0.0386,-0.0264,-0.0466,0.0679,-0.015,0.0026,-0.0032,-0.0507,0.0428,-0.0191,0.0091,0.0211,-0.0183,0.0278,-0.0259,0.0214,0.0295,0.0367,0.016,-0.0335,-0.0222,-0.0031,-0.0112,0.0342,-0.0164,-0.0122,0.0115,0.073,0.0144],
        b2: [0.447,0.5972,1.4097,0.1292,-0.1401,-0.0432,-2.4075,-0.6739,-0.0892,-0.0966],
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
