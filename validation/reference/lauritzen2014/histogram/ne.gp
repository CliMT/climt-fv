#set terminal pdf enhanced color "'Verdana,bold,20'"
set terminal postscript eps enhanced color  "'Verdana,bold,14'"
set out "ne.eps"
set size 2.1,3.1

set multiplot #layout 3,2

set boxwidth 0.75 absolute
set style fill solid 1.00 border -1
set style data histogram
set style histogram cluster gap 1
set xtics nomirror rotate by -30 font ",20"
set mxtics 2
set grid
set yrange [0:3.0]
set xlabel " "


set title "minimal resolution {/Symbol Dl}_m (Cosine bells)" font "Helvetica,32"
set size 2.0,0.9
set origin 0.0,2.25
set key outside horizontal font ",20"
#set key left
set ylabel "{/Symbol Dl}_m" font ",20"
#set ylabel "{/Symbol Dl}_m" font "Helvetica,30"
plot 'all.txt' using ($3) t "un",'' using ($4):xtic(2) t "sp",\
'' using  ($0-0.161):((2.9)):3 w labels right rotate by 90 offset 0,0.5  t '',\
'' using  ($0+0.17):((2.9)):4 w labels right rotate by 90 offset 0,0.5  t ''

set yrange [0.5:3.9]
set size 2.0,1.0
set origin 0.0,1.1
set ylabel "{/Symbol k}_2" font "Helvetica,30"
set title "optimal convergence rate for l_2 (Gaussian hills)" font "Helvetica,32"
plot 'all.txt' using ($5) t "un",'' using ($7):xtic(2) t "sp",\
'' using  ($0-0.161):((3.8)):5 w labels right rotate by 90 offset 0,0.5  t '',\
'' using  ($0+0.17):((3.8)):7 w labels right rotate by 90 offset 0,0.5  t ''

set yrange [0.5:3.9]
set size 2.0,1.0
set origin 0.0,0.05
set ylabel "{/Symbol k}_{/Symbol \245}" font "Helvetica,30"
set title "optimal convergence rate for l_{/Symbol \245} (Gaussian hills)" font "Helvetica,32"
plot 'all.txt' using ($6) t "un",'' using ($8):xtic(2) t "sp",\
'' using  ($0-0.161):((3.8)):6 w labels right rotate by 90 offset 0,0.5  t '',\
'' using  ($0+0.17):((3.8)):8 w labels right rotate by 90 offset 0,0.5  t ''